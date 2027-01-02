"""
[핵심 스크립트 O]
- 채팅(맥락 O)과 단문 번역(맥락 X) API에서 공통적으로 사용하는 서비스
- 서버 시작 시 모델 설정 정리 및 요청한 모델을 호출하는 스크립트
"""
from src.common.utils import load_config
from src.serving.backend.model_clients import ct2, vllm


config = load_config("config/config.yaml")
chat_cfg = config["serving"]["chat_test"]

CLIENTS = {
    "ct2": ct2,
    "vllm": vllm,
}

def build_model_registry(backends: dict) -> dict[str, dict]:
    """
    [핵심 함수 X]
    - 모델명 기반으로 서버 유형별 설정값을 조회
    - config의 backends필드의 값을 받아 특정 딕셔너리 형식으로 모델 레지스트리를 반환
    """
    registry = {}

    for backend_type, backend in backends.items():
        if backend_type not in CLIENTS:
            raise ValueError(f"지원하지 않는 서버 유형: {backend_type}")

        for name, settings in backend["models"].items():
            if name in registry:
                raise ValueError(f"중복된 모델명: {name}")

            # 모델별 URL이 있으면 우선 사용하고, 없으면 서버 공통 URL을 사용합니다.
            url = settings.get("url") or backend.get("url")
            if not url:
                raise ValueError(f"{name}의 서버 URL이 없습니다")

            if backend_type == "ct2" and not settings.get("directions"):
                raise ValueError(f"{name}의 번역 방향 설정이 없습니다")

            if backend_type == "vllm" and not settings.get("model_id"):
                raise ValueError(f"{name}의 model_id가 없습니다")

            registry[name] = {
                **settings,
                "type": backend_type,
                "url": url,
            }

    return registry

MODEL_REGISTRY= build_model_registry(chat_cfg["backends"])

if chat_cfg["default_model"] not in MODEL_REGISTRY:
    raise ValueError(f"등록되지 않은 모델: {chat_cfg['default_model']}")

async def translate(
    text: str,
    src: str,
    tgt: str,
    speaker: str,
    context: list[dict],
    model: str,
) -> dict:
    """
    [핵심 함수 O]
    - 요청한 모델의 설정을 찾아 해당 번역 서버를 호출
    """
    backend = MODEL_REGISTRY.get(model)
    if backend is None:
        raise ValueError(f"등록되지 않은 모델: {model}")

    client = CLIENTS[backend["type"]]

    return await client.translate(
        text=text,
        src=src,
        tgt=tgt,
        speaker=speaker,
        context=context,
        model=model,
        backend=backend,
    )


async def close():
    """
    [핵심 함수 X]
    - FastAPI 앱 종료 시 두 클라이언트의 HTTP 연결을 정리
    """
    await ct2.close()
    await vllm.close()
    