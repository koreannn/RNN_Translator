"""
[핵심 스크립트 O]
- main 이외의 스크립트들을 모아 실질적으로 백엔드를 구성하고 동작시키는 스크립트
- FastAPI 앱 생성, HTTP & WebSocket 경로 등록
"""
from fastapi import FastAPI

from src.common.utils import load_config
from src.serving.backend.chat import router as chat_router
from src.serving.backend.translation_api import router as translation_router


config = load_config("config/config.yaml")
gw_cfg = config["serving"]["gateway"]

app = FastAPI(title="Translation API")

app.include_router(translation_router)
app.include_router(chat_router)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models": list(gw_cfg["backends"]),
    }