"""
[핵심 스크립트 O]
- 단문 번역 요청 검증 및 선택한 MLflow 모델 서버를 호출
"""
import time

import httpx
from fastapi import APIRouter, HTTPException
from loguru import logger
from pydantic import BaseModel, Field

from src.common.utils import load_config


config = load_config("config/config.yaml")
gw_cfg = config["serving"]["gateway"]

SUPPORTED_PAIRS = {("ko", "en")}

router = APIRouter()


class TranslateRequest(BaseModel):
    text: str = Field(min_length=1, max_length=gw_cfg["max_chars"])
    source_language: str = "ko"
    target_language: str = "en"
    model: str | None = None


class TranslateResponse(BaseModel):
    translated_text: str
    model: str
    latency_ms: float


async def request_translation(text: str, model: str) -> str:
    """MLflow 모델 서버를 호출하고 번역문을 반환합니다."""
    url = f"{gw_cfg['backends'][model]}/invocations"
    payload = {"dataframe_records": [{"text": text}]}

    async with httpx.AsyncClient(timeout=gw_cfg["timeout_sec"]) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()

    try:
        translation = resp.json()["predictions"][0]["translation"]
        if not isinstance(translation, str):
            raise ValueError("번역문이 문자열이 아닙니다")
        return translation
    except (ValueError, KeyError, IndexError, TypeError) as e:
        logger.error(f"{model} 응답 형식 오류: {e!r}")
        raise HTTPException(
            status_code=502,
            detail=f"{model} 번역 응답 형식 오류",
        ) from e


@router.post("/v1/translate", response_model=TranslateResponse)
async def translate(req: TranslateRequest):
    # 1. 입력 검증과 모델 선택
    src = req.source_language
    tgt = req.target_language

    if (src, tgt) not in SUPPORTED_PAIRS:
        raise HTTPException(
            status_code=400,
            detail=f"지원하지 않는 언어 쌍: {src}→{tgt}",
        )

    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="빈 문장은 번역할 수 없습니다")

    model = req.model or gw_cfg["default_model"]
    if model not in gw_cfg["backends"]:
        raise HTTPException(status_code=400, detail=f"없는 모델: {model}")

    # 2. 번역 요청과 소요시간 측정
    start = time.perf_counter()

    try:
        translated = await request_translation(text, model)
    except httpx.TimeoutException as e:
        raise HTTPException(
            status_code=504,
            detail=f"{model} 응답 시간 초과",
        ) from e
    except httpx.HTTPError as e:
        logger.error(f"{model} 호출 실패: {e!r}")
        raise HTTPException(
            status_code=502,
            detail=f"{model} 모델 서버 오류",
        ) from e

    latency_ms = (time.perf_counter() - start) * 1000

    # 3. 결과 반환
    logger.info(
        f"model={model} chars={len(text)} latency_ms={latency_ms:.0f}"
    )

    return TranslateResponse(
        translated_text=translated,
        model=model,
        latency_ms=round(latency_ms, 1),
    )