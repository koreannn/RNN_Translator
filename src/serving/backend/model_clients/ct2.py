"""
[핵심 스크립트 O]
- CPU 서버에서 실행 중인 CT2 추론 엔진 기반 번역 API를 호출
"""
import time

import httpx

from src.common.utils import load_config


config = load_config("config/config.yaml")
chat_cfg = config["serving"]["chat_test"]

_client = httpx.AsyncClient(timeout = chat_cfg["timeout_sec"])


async def translate(
    text: str,
    src: str,
    tgt: str,
    speaker: str,
    context: list[dict],
    model: str,
    backend: dict,
) -> dict:
    direction = f"{src}2{tgt}"
    if direction not in backend["directions"]:
        raise ValueError(f"{model}이 지원하지 않는 번역 방향: {src}→{tgt}")

    payload = {
        "text": text,
        "source_language": src,
        "target_language": tgt,
    }

    start = time.perf_counter()
    resp = await _client.post(
        f"{backend['url'].rstrip('/')}/v1/translate",
        json=payload,
    )
    resp.raise_for_status()
    latency_ms = (time.perf_counter() - start) * 1000

    try:
        translated = resp.json()["translated_text"]
        if not isinstance(translated, str) or not translated.strip():
            raise ValueError("번역문이 비어 있습니다")
    except (ValueError, KeyError, TypeError) as e:
        raise ValueError(f"{model} 번역 서버의 응답 형식이 잘못됐습니다") from e

    return {
        "translated": translated.strip(),
        "model": model,
        "latency_ms": round(latency_ms, 1),
        "context_used": 0,
    }


async def close():
    await _client.aclose()