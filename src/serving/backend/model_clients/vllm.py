"""
[핵심 스크립트 O]
- 이전 대화 + 현재 메시지를 기반으로 번역 프롬프트를 구성하고, vLLM 서버를 호출
"""

import asyncio
import time
from functools import lru_cache
from typing import Literal, TypedDict

import httpx
from transformers import AutoTokenizer

from src.common.utils import load_config
from src.model.llm.postprocess import clean_translation


config = load_config("config/config.yaml")
chat_cfg = config["serving"]["chat_test"]
prompt_cfg = chat_cfg["prompt"]

LANG_NAME = {"ko": "Korean", "en": "English"}
SPEAKER = {"customer": "Customer", "agent": "Agent"}

_client = httpx.AsyncClient(timeout=chat_cfg["timeout_sec"])


class Turn(TypedDict):
    role: Literal["customer", "agent"]
    text: str


@lru_cache
def get_tokenizer(tokenizer_id: str):
    return AutoTokenizer.from_pretrained(tokenizer_id)


def format_turn(turn: Turn) -> str:
    return f"{SPEAKER[turn['role']]}: {turn['text']}"


def trim_context(context: list[Turn], tokenizer_id: str) -> list[Turn]:
    """
    [핵심 함수 O]
    - 최근 대화부터 토큰 예산에 맞춰 남긴 뒤 시간순으로 반환
    """
    if not context:
        return []

    tokenizer = get_tokenizer(tokenizer_id)
    budget = chat_cfg["max_context_tokens"]
    kept = []

    for turn in reversed(context):
        tokens = tokenizer.encode(format_turn(turn), add_special_tokens=False)
        n_tokens = len(tokens) + 1  # 줄바꿈 포함

        if n_tokens > budget:
            break

        kept.append(turn)
        budget -= n_tokens

    return list(reversed(kept))


def build_messages(
    text: str,
    src: str,
    tgt: str,
    speaker: str,
    context: list[Turn],
) -> list[dict[str, str]]:
    context_block = ""

    if context:
        history = "\n".join(format_turn(turn) for turn in context)
        context_block = prompt_cfg["context"].format(history=history).rstrip() + "\n\n"

    user = prompt_cfg["user"].format(
        context=context_block,
        speaker=SPEAKER[speaker],
        source=text,
        src_lang=LANG_NAME[src],
        tgt_lang=LANG_NAME[tgt],
    )

    return [
        {"role": "system", "content": prompt_cfg["system"]},
        {"role": "user", "content": user},
    ]


async def translate(
    text: str,
    src: str,
    tgt: str,
    speaker: str,
    context: list[Turn],
    model: str,
    backend: dict,
) -> dict:
    """
    [핵심 함수 O]
    - 실질적으로 모델을 불러오고 번역을 수행하는 함수
    """
    if (src, tgt) not in {("ko", "en"), ("en", "ko")}:
        raise ValueError(f"지원하지 않는 번역 방향: {src}→{tgt}")

    if speaker not in SPEAKER:
        raise ValueError(f"알 수 없는 화자: {speaker}")

    tokenizer_id = backend.get("tokenizer_id", backend["model_id"])

    # 토크나이저를 처음 불러오더라도 다른 채팅 요청을 처리할 수 있도록
    if context:
        context = await asyncio.to_thread(trim_context, context, tokenizer_id)

    payload = {
        "model": backend["model_id"],
        "messages": build_messages(text, src, tgt, speaker, context),
        "temperature": 0.0,
        "max_tokens": chat_cfg["max_output_tokens"],
        "chat_template_kwargs": {"enable_thinking": False},
    }

    start = time.perf_counter()
    resp = await _client.post(
        f"{backend['url'].rstrip('/')}/v1/chat/completions",
        json=payload,
    )
    resp.raise_for_status()
    latency_ms = (time.perf_counter() - start) * 1000

    try:
        raw = resp.json()["choices"][0]["message"]["content"]
        if not isinstance(raw, str):
            raise ValueError("번역문이 문자열이 아닙니다")

        translated = clean_translation(raw)
        if not translated:
            raise ValueError("번역문이 비어 있습니다")
    except (ValueError, KeyError, IndexError, TypeError) as e:
        raise ValueError(f"{model} 번역 서버의 응답 형식이 잘못됐습니다") from e

    return {
        "translated": translated,
        "model": model,
        "latency_ms": round(latency_ms, 1),
        "context_used": len(context),
    }


async def close():
    await _client.aclose()