"""
번역 결과 직접 변경 시 평가지표 변화를 보기 위한 API
(실행: uv run uvicorn src.evaluation.get_metric_score_api:app --port 8100)
- COMET: 
"""
import json

import torch

from contextlib import asynccontextmanager
from pathlib import Path

from loguru import logger
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.evaluation.metrics import compute_bleu, compute_chrf, _load_comet_model

PREDICTION_DIR = Path("outputs/predictions")
PREDICTION_FILES = {
    "1.7B": "qwen3-1.7b-zeroshot-natural-ko2en.jsonl",
    "4B": "qwen3-4b-zeroshot-natural-ko2en.jsonl",
    "8B": "qwen3-8b-zeroshot-natural-ko2en.jsonl",
}
EXAMPLES = {} # id -> {"원문(source)", "정답 문장(reference)", "모델의 예측문장(hypotheses)": {모델: {"text", "comet"}}}

def load_examples():
    for model, name in PREDICTION_FILES.items():
        path = PREDICTION_DIR / name
        if not path.exists():
            logger.warning(f"예측 파일 없음 - 건너뜀: {path}")
            continue
        with open(path, encoding = "utf-8") as f:
            for line in f:
                r = json.loads(line)
                ex = EXAMPLES.setdefault(r["id"], {"source": r["source"], "reference": r["reference"], "hypotheses": {}})
                ex["hypotheses"][model] = {"text": r["hypothesis"], "comet": r.get("comet")}
    
    logger.info(f"예시 {len(EXAMPLES)}개 로드")

@asynccontextmanager
async def lifespan(app):
    _load_comet_model().eval()
    load_examples()
    yield


app = FastAPI(title = "Metric Playground", lifespan = lifespan)


class ScoreRequest(BaseModel):
    source: str = Field(min_length = 1)
    reference: str = Field(min_length = 1)
    candidates: list[str] = Field(min_length = 1, max_length = 20)
    target_lang: str = "en" # BLEU 토큰화 선택용 (ko면 char)


class CandidateScore(BaseModel):
    text: str
    comet: float
    chrf: float
    bleu: float
    delta_comet: float # 첫 후보 대비


class ScoreResponse(BaseModel):
    results: list[CandidateScore]


@app.get("/health")
def health():
    return {"status": "ok", "examples": len(EXAMPLES), "models": list(PREDICTION_FILES)}


@app.get("/v1/examples/{example_id}")
def get_example(example_id: str):
    if example_id not in EXAMPLES:
        raise HTTPException(404, f"없는 id: {example_id}")
    return {"id": example_id, **EXAMPLES[example_id]}


@app.post("/v1/score", response_model = ScoreResponse)
def score(req: ScoreRequest):
    if req.target_lang not in ("en", "ko"):
        raise HTTPException(400, f"target language는 en 또는 ko이어야합니다 (현재 target_lang: {req.target_lang})")
    candidates = [c.strip() for c in req.candidates]
    
    # 1. COMET
    model = _load_comet_model()
    data = [{"src": req.source, "mt": c, "ref": req.reference} for c in candidates]
    with torch.inference_mode():
        comets = [float(x) for x in model.predict_step(model.prepare_for_inference(data)).scores]
    
    # 2. chrF, BLEU
    results = [
        CandidateScore(
            text = c,
            comet = round(comet, 4),
            chrf = round(compute_chrf([c], [req.reference]), 2),
            bleu = round(compute_bleu([c], [req.reference], req.target_lang), 2),
            delta_comet = round(comet - comets[0], 4),
        )
        for c, comet in zip(candidates, comets)
    ]
    return ScoreResponse(results = results)
    