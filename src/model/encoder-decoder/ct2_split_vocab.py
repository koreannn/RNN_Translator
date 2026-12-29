"""
[메인 스크립트 X]
- 원본 vocab에 대해 CT2가 한국어 vocab과 영어 vocab을 따로 읽도록 원본 vocab을 분리해 두 파일로 저장하는 스크립트
- json은 아래와 같이 생성됨
checkpoints/
├── opus-mt-tc-big-ko-en-ct2-int8/
│   ├── source_vocabulary.json  ← 한국어
│   └── target_vocabulary.json  ← 영어
└── opus-mt-tc-big-en-ko-ct2-int8/
    ├── source_vocabulary.json  ← 영어
    └── target_vocabulary.json  ← 한국어
"""
import argparse
import json

from pathlib import Path
from loguru import logger

def load_vocab(path: Path) -> list[str]:
    """
    [메인 함수 O]
    - 원본 vocab을 전처리하여 반환: <pad>토큰 제거 / 원본 vocab을 ID순으로 정렬
    """
    vocab = json.loads(path.read_text(encoding = "utf-8"))
    tokens = sorted(vocab, key = vocab.get) # ID순으로 정렬 - e.g., 원본: {"나":1 , "가": 0, "<pad>": 2, ...} -> ["가", "나", ...]
    
    if any(vocab[token] != idx for idx, token in enumerate(tokens)): 
        raise ValueError(f"어휘 ID가 0부터 연속되지 않습니다 - {path}")
    
    if tokens and tokens[-1] == "<pad>":
        tokens.pop()
    
    return tokens

def split_vocab(hf_dir: Path, ct2_dir: Path) -> None:
    source = load_vocab(hf_dir / "vocab.json")
    target = load_vocab(hf_dir / "target_vocab.json")
    shared_path = ct2_dir / "shared_vocabulary.json"
    
    shared = json.loads(shared_path.read_text(encoding = "utf-8"))
    if shared != source:
        raise ValueError("CT2 공유 vocab과 HF 원문 어휘가 다릅니다. 모델 번역 방향을 확인하세요.")
    
    for filename, tokens in [
        ("source_vocabulary.json", source),
        ("target_vocabulary.json", target),
    ]:
        path = ct2_dir / filename
        path.write_text(json.dumps(tokens, ensure_ascii = False), encoding = "utf-8")
        logger.info(f"{filename} 저장 완료 ({len(tokens):,}개)")
    
    shared_path.unlink() # 두 파일 모두 저장된 후 공유 vocab은 제거
    

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("hf_dir", type = Path, help = "변환에 사용한 HF 모델 디렉터리")
    parser.add_argument("ct2_dir", type = Path, help = "변환된 CT2 모델 디렉터리")
    args = parser.parse_args()
    
    split_vocab(args.hf_dir, args.ct2_dir)
