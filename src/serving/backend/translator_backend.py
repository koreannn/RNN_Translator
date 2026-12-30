import time
from functools import lru_cache
from typing import Literal, TypedDict

import httpx
from transformers import AutoTokenizer

from src.common.utils import load_config
from src.model.llm.postprocess import clean_translation

config = load_config("config/config.yaml")
chat_cfg = config["serving"]["chat_test"]
prompt_cfg = chat_cfg["prompt"] # 평가용 llm.prompt(v2)와 별개인 채팅용 프롬프트

LANG_NAME = {"ko": "Korean", "en": "English"}
SPEAKER = {"customer": "Customer", "agent": "Agent"}

_client = httpx.AsyncClient(timeout = chat_cfg["timeout_sec"]) # 연결 재사용


class Turn(TypedDict):
    role: Literal["customer", "agent"]
    text: str # 원문 (말한 사람의 언어)


@lru_cache
def get_tokenizer(model_id: str): # 토큰 수 세기용. 모델별로 한 번만 로드
    return AutoTokenizer.from_pretrained(model_id)


def format_turn(turn: Turn) -> str:
    return f"{SPEAKER[turn['role']]}: {turn['text']}"


def trim_context(context: list[Turn], model_id: str) -> list[Turn]: # 최근 턴부터 채우고, 상한을 넘으면 오래된 턴 제외
    tokenizer = get_tokenizer(model_id)
    budget = chat_cfg["max_context_tokens"]
    kept: list[Turn] = []
    for turn in reversed(context):
        n_tokens = len(tokenizer.encode(format_turn(turn), add_special_tokens = False)) + 1 # +1: 줄바꿈
        if n_tokens > budget:
            break
        kept.append(turn)
        budget -= n_tokens
    return list(reversed(kept))


def build_messages(text: str, src: str, tgt: str, speaker: str, context: list[Turn]) -> list[dict[str, str]]:
    # 맥락 블록: 앞 대화가 있을 때만 넣음. 없으면 빈 문자열 → 나머지 지시문은 동일
    if context:
        history = "\n".join(format_turn(turn) for turn in context)
        context_block = prompt_cfg["context"].format(history = history).rstrip() + "\n\n"
    else:
        context_block = ""

    user = prompt_cfg["user"].format(
        context = context_block,
        speaker = SPEAKER[speaker],
        source = text,
        src_lang = LANG_NAME[src],
        tgt_lang = LANG_NAME[tgt],
    )
    return [
        {"role": "system", "content": prompt_cfg["system"]}, # 방향이 없는 고정 문장 → prefix caching 유지
        {"role": "user", "content": user},
    ]


async def translate(text: str, src: str, tgt: str, speaker: str, context: list[Turn], model: str) -> dict:
    if model not in chat_cfg["backends"]:
        raise ValueError(f"없는 모델: {model}")
    backend = chat_cfg["backends"][model]

    context = trim_context(context, backend["model_id"])
    payload = {
        "model": backend["model_id"],
        "messages": build_messages(text, src, tgt, speaker, context),
        "temperature": 0.0, # 평가 때와 같은 greedy
        "max_tokens": chat_cfg["max_output_tokens"],
        "chat_template_kwargs": {"enable_thinking": False}, # Qwen3 추론 모드 끄기
    }

    start = time.perf_counter()
    resp = await _client.post(f"{backend['url']}/v1/chat/completions", json = payload)
    resp.raise_for_status() # 실패는 chat_backend에서 잡아 error 이벤트로 보냄
    latency_ms = (time.perf_counter() - start) * 1000

    raw = resp.json()["choices"][0]["message"]["content"]
    return {
        "translated": clean_translation(raw),
        "model": model,
        "latency_ms": round(latency_ms, 1),
        "context_used": len(context), # 상한에 잘린 뒤 실제로 넣은 턴 수
    }