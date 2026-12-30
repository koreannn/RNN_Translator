from datasets import Dataset
from loguru import logger

from src.data_pipeline.loader import sample
from src.model.llm.prompt import build_prompt


def to_prompt_completion(split, tokenizer, llm_cfg, direction):
    # prompt: zero-shot 추론과 같은 입력(build_prompt), completion: 정답 번역 + 종료 토큰
    eos = tokenizer.eos_token # Qwen3: <|im_end|> → 번역이 끝나면 멈추는 법을 학습
    return Dataset.from_list([
        {"prompt": build_prompt(ex["source"], tokenizer, llm_cfg, direction), "completion": ex["target"] + eos}
        for ex in split
    ])


def filter_by_length(dataset, tokenizer, max_seq_length):
    # 잘라서 학습하면 번역을 중간에 끊는 법을 배우므로, 상한을 넘는 예시는 자르지 않고 제외
    def fits(ex):
        return len(tokenizer(ex["prompt"] + ex["completion"], add_special_tokens = False)["input_ids"]) <= max_seq_length

    before = len(dataset)
    dataset = dataset.filter(fits)
    logger.info(f"max_seq_length({max_seq_length}) 초과로 제외: {before - len(dataset)} / {before}")
    return dataset


def build_sft_datasets(splits, tokenizer, llm_cfg, seed, direction): # RNN과 같은 split에서 샘플링 (test는 사용하지 않음)
    # direction: ("Korean", "English") 등. splits의 source/target과 같은 방향이어야 함 (둘 다 config의 data.direction에서 옴)
    lora_cfg = llm_cfg["lora"]
    datasets = {}
    for name, size in (("train", lora_cfg["train_size"]), ("valid", lora_cfg["valid_size"])):
        sampled = sample(splits[name], size, seed)
        datasets[name] = filter_by_length(to_prompt_completion(sampled, tokenizer, llm_cfg, direction), tokenizer, lora_cfg["max_seq_length"])
    return datasets["train"], datasets["valid"]