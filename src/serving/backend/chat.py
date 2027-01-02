"""
[핵심 스크립트 O]
- 고객-상담원 간 대화 동작을 관리하는 백엔드 (채팅 화면, WebSocket, 대화 기록 관리)
"""
import itertools
from pathlib import Path

import httpx
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from loguru import logger

from src.serving.backend.translation_service import MODEL_REGISTRY, chat_cfg, translate

router = APIRouter()
STATIC_DIR = Path(__file__).resolve().parents[1] / "frontend"
ROLES = chat_cfg["roles"] # {"customer": "en", "agent": "ko"}


class ChatRoom:
    """
    [핵심 클래스 O]
    - 대화 세션 하나를 정의함. 메모리에만 저장하므로 서버 재시작 시 초기화됨
    """
    def __init__(self):
        self.connections: dict[str, WebSocket] = {}
        self.history: list[dict] = [] # {"id", "role", "text", "translated", "model", "latency_ms", "context_used"}
        self._ids = itertools.count(1) # 메시지 id (sent·translating·message·meta·error가 같은 id를 공유)

    def next_id(self) -> int:
        return next(self._ids)

    async def send(self, role: str, data: dict):
        ws = self.connections.get(role)
        if ws is None:
            return
        try:
            await ws.send_json(data)
        except (RuntimeError, WebSocketDisconnect): # 보내는 사이에 상대가 끊긴 경우
            logger.warning(f"{role}에게 보내지 못함: {data.get('type')}")


room = ChatRoom()


@router.get("/")
def index(): # 고객·상담원 화면을 나란히
    return FileResponse(STATIC_DIR / "index.html")


@router.get("/customer")
@router.get("/agent")
def page(): # 역할별 화면 (index.html이 iframe으로 불러감)
    return FileResponse(STATIC_DIR / "chat.html")


# ── 도우미 ────────────────────────────────────────────────────────
def other_role(role: str) -> str:
    return "agent" if role == "customer" else "customer"


def select_context(context_turns: int) -> list[dict]: # 0: 맥락 없음, 음수: 전체, 양수: 최근 N턴
    if context_turns == 0:
        return []
    turns = room.history if context_turns < 0 else room.history[-context_turns:]
    return [{"role": turn["role"], "text": turn["text"]} for turn in turns]


def parse_request(data: dict) -> tuple[str, str, int]: # 요청 검증 → (text, model, context_turns)
    text = str(data.get("text", "")).strip()
    if not text:
        raise ValueError("빈 메시지는 보낼 수 없습니다")
    if len(text) > chat_cfg["max_chars"]:
        raise ValueError(f"메시지는 {chat_cfg['max_chars']}자 이하여야 합니다")

    model = data.get("model") or chat_cfg["default_model"]
    if model not in MODEL_REGISTRY:
        raise ValueError(f"없는 모델: {model}")

    context_turns = data.get("context_turns", 0)
    if isinstance(context_turns, bool) or not isinstance(context_turns, int): # bool은 int의 하위 타입이라 따로 막음
        raise ValueError("context_turns는 정수여야 합니다")
    return text, model, context_turns


# ── WebSocket ────────────────────────────────────────────────────
@router.websocket("/ws/{role}")
async def chat_ws(websocket: WebSocket, role: str):
    if role not in ROLES:
        await websocket.close(code = 1008)
        return
    await websocket.accept()
    room.connections[role] = websocket
    logger.info(f"{role} 연결")
    if room.history: # 새로고침해도 지난 대화가 다시 그려지도록
        await websocket.send_json({"type": "history", "messages": room.history})

    try:
        while True:
            data = await websocket.receive_json() # {"text", "model", "context_turns"}
            await handle_message(role, data)
    except WebSocketDisconnect:
        if room.connections.get(role) is websocket: # 같은 역할로 새 탭이 들어와 교체된 경우는 건드리지 않음
            room.connections.pop(role, None)
        logger.info(f"{role} 연결 종료")


async def handle_message(role: str, data: dict):
    """
    [핵심 함수 O]
    - 사실상 고객-상담원 간 대화를 어떻게 동작시킬지 그 자체
    """
    other = other_role(role)
    msg_id = room.next_id()

    # 1) 요청 검증
    try:
        text, model, context_turns = parse_request(data)
    except ValueError as e:
        await room.send(role, {"type": "error", "id": msg_id, "detail": str(e)})
        return

    # 2) 맥락: 이번 메시지를 history에 넣기 전에 뽑아야 자기 자신이 맥락에 안 들어감
    context = select_context(context_turns)

    # 3) 보낸 쪽엔 내 말풍선, 받는 쪽엔 "번역 중…"
    await room.send(role, {"type": "sent", "id": msg_id, "text": text})
    await room.send(other, {"type": "translating", "id": msg_id})

    # 4) 번역
    try:
        result = await translate(text, ROLES[role], ROLES[other], role, context, model)
    except (httpx.HTTPError, ValueError, KeyError) as e:
        detail = f"{model} 번역 서버 오류" if isinstance(e, httpx.HTTPError) else str(e)
        logger.error(f"번역 실패 id={msg_id} model={model}: {e!r}")
        error = {"type": "error", "id": msg_id, "detail": detail}
        await room.send(role, error)
        await room.send(other, error) # 받는 쪽의 "번역 중…" 말풍선을 실패로 바꿈
        return

    # 5) 기록 → 6) 양쪽 화면에 전달
    room.history.append({"id": msg_id, "role": role, "text": text, **result})
    await room.send(other, {"type": "message", "id": msg_id, "from": role, "original": text, **result})
    await room.send(role, {"type": "meta", "id": msg_id, **result})

    logger.info(
        f"id={msg_id} {role}→{other} model={result['model']} "
        f"context={result['context_used']}/{context_turns} latency_ms={result['latency_ms']:.0f}"
    )
