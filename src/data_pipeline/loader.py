"""
모든 모델이 데이터를 받는 유일한 진입점
- 학습: load_splits(config) -> {"train", "valid"}, 컬럼은 source / target (+ 메타·태그)
- 평가: get_eval_examples(config, sample_size) -> [{"id", "source", "reference", 태그...}]
토큰화·프롬프트 구성은 여기 두지 않는다. 이 모듈은 모델 코드를 import하지 않는다.
"""
from datasets import Dataset, load_dataset
from loguru import logger

DIRECTIONS = {  # 방향 -> (입력 컬럼, 정답 컬럼)
    "ko2en": ("korean", "english"),
    "en2ko": ("english", "korean"),
}

TAG_COLUMNS = ["domain", "subdomain", "en_words", "ko_chars", "has_number", "has_negation", "has_condition", "n_clauses"]

def _dataset_cfg(config):
    """
    [메인 함수 X]
    - config의 data필드를 불러오기 위한 함수
    """
    return config["data"]["datasets"][config["data"]["choice_dataset"]]


def _load(config, split):
    """
    [메인 함수 X]
    - 선택된 데이터셋에서 필요한 split(train, valid, test_natural 등)중 한 가지만 Dataset으로 반환
    """
    cfg = _dataset_cfg(config)
    return load_dataset(cfg["repo"], cfg.get("subset"), split = split)


def _columns(config):
    """
    [메인 함수 X]
    - config에 적힌 번역 방향에 따라 입력과 정답으로 쓸 컬럼 이름을 반환
    - load_splits()에서 이 함수를 사용해 컬럼 이름을 source(입력)와 target(정답)으로 변경함
    """
    direction = config["data"]["direction"]
    if direction not in DIRECTIONS:
        raise ValueError(f"알 수 없는 direction: {direction} ({' | '.join(DIRECTIONS)})")
    return DIRECTIONS[direction]  # (입력 컬럼, 정답 컬럼)


def sample(split: Dataset, size: int | None, seed: int) -> Dataset:
    """
    [메인 함수 X]
    - split에서 특정 크기(size개)만큼의 데이터셋만 셔플 추출하고싶을 경우 사용
    - size를 지정하지 않거나 split 크기보다 클 경우 split을 통째로 반환(셔플X)
    - seed가 같을 경우 항상 같은 문장이 뽑힘
    """
    if size is None or size > len(split):
        return split
    return split.shuffle(seed = seed).select(range(size))


def load_splits(config):
    """
    [메인 함수 O]
    - 학습용 train & valid 데이터셋을 {"train": ..., "valid": ...} 형태로 반환
    - 번역 방향에 맞춰 컬럼 이름을 source(입력) / target(정답) 으로 통일
    - train_domains 지정 시 해당 도메인만을 학습/검증 데이터셋으로 활용(None일 경우 모두 사용)
    """
    
    source_col, target_col = _columns(config)
    domains = config["data"].get("train_domains")  # None이면 전체 도메인
    split_names = _dataset_cfg(config)["splits"]

    splits = {}
    for name in ("train", "valid"):
        split = _load(config, split_names[name])
        if domains:
            split = split.filter(lambda batch: [d in domains for d in batch], input_columns = "domain", batched = True)
        split = split.rename_column("source", "origin")  # 출처("aihub") 컬럼을 먼저 비켜둔다
        splits[name] = split.rename_columns({source_col: "source", target_col: "target"})
        logger.info(f"{name}: {len(splits[name])}행")
    return splits


def get_eval_examples(config, sample_size = None): # 평가용 test 예시 반환
    test_sets = _dataset_cfg(config)["splits"]["test"]  # {평가셋 이름: HF split 이름}
    test_set = config["data"]["choice_test_set"]
    if test_set not in test_sets:
        raise ValueError(f"알 수 없는 choice_test_set: {test_set} ({' | '.join(test_sets)})")
    source_col, reference_col = _columns(config)

    # 파일이 서브도메인별로 몰린 순서라 앞에서 자르면 치우친다 -> sample로 섞어서 추출
    test = sample(_load(config, test_sets[test_set]), sample_size, config["seed"])
    return [
        {"id": row["id"], "source": row[source_col], "reference": row[reference_col], **{k: row[k] for k in TAG_COLUMNS}}
        for row in test
    ]