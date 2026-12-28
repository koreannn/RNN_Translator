import re
import time
import mlflow
import transformers
import sys

from functools import partial
from pathlib import Path
from loguru import logger
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.common.utils import load_config, resolve_device, set_seed
from src.data_pipeline.loader import get_eval_examples, TAG_COLUMNS
from src.evaluation.metrics import evaluate, save_predictions, get_length_bins, get_target_lang, evaluate_by_length, flatten_length_metrics, format_length_breakdown
from src.evaluation.efficiency import count_parameters, reset_peak_vram, get_peak_vram_mb, measure_ms, summarize_latency


def get_generation_kwargs(mt_cfg):
    return {"num_beams": mt_cfg["num_beams"], "max_new_tokens": mt_cfg["max_new_tokens"]}


_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"'”’)\]])\s+") # 문장부호(+닫는 따옴표·괄호) 뒤 공백에서 분리


def split_segments(text, split_sentences): # 원문 → 줄별 번역 단위 [[문장, ...], ...] (줄바꿈은 번역 후 복원)
    lines = [line.strip() for line in text.split("\n") if line.strip()]
    if not split_sentences:
        return [[text.strip()]]
    return [[s for s in _SENTENCE_END.split(line) if s.strip()] for line in lines]


def hf_translate(model, tokenizer, segments, device, mt_cfg):
    """
    [핵심 함수 O]
    - 일반적인 HF기반 추론(vs CTranslate2 기반 추론)
    - 반환값: 번역문, 입력 잘림, EOS로 끝남, 걸린 시간(ms)
    """
    encoded = tokenizer(segments, truncation = True, max_length = mt_cfg["max_length"], padding = True, return_tensors = "pt")
    truncated = (encoded["attention_mask"].sum(dim = 1) >= mt_cfg["max_length"]).tolist()
    encoded = encoded.to(device)
    gen_ids, ms = measure_ms(
        lambda: model.generate(**encoded, **get_generation_kwargs(mt_cfg)),
        device,
    )
    translations = [s.strip() for s in tokenizer.batch_decode(gen_ids, skip_special_tokens = True)]
    stopped = [bool((row[1:] == tokenizer.eos_token_id).any()) for row in gen_ids]
    return translations, truncated, stopped, ms


def ct2_translate(translator, tokenizer, source_id_to_token, segments, device, mt_cfg):
    """
    [핵심 함수 O]
    - CTranslate2 기반 추론
    - 반환값: 번역문, 입력 잘림, EOS로 끝남, 걸린 시간(ms)
    """
    ids = tokenizer(segments, truncation = True, max_length = mt_cfg["max_length"])["input_ids"]
    truncated = [len(x) >= mt_cfg["max_length"] for x in ids] # [bool, bool, bool, ...]
    tokens = [[source_id_to_token[idx] for idx in row] for row in ids] # [[토큰들], [토큰들], [토큰들], ...]
    results, ms = measure_ms(
        lambda: translator.translate_batch(tokens, beam_size = mt_cfg["num_beams"], max_decoding_length = mt_cfg["max_new_tokens"]),
        device,
    )
    outputs = [r.hypotheses[0] for r in results]
    translations = [tokenizer.convert_tokens_to_string(t).strip() for t in outputs]
    stopped = [len(t) < mt_cfg["max_new_tokens"] for t in outputs]
    return translations, truncated, stopped, ms


def generate_predictions(translate_fn, examples, mt_cfg):
    """
    [핵심 함수 O]
    - HF 기반 추론 | CTranslate2 기반 추론 중 하나를 받아 실질적으로 번역문을 생성하는 함수
    """
    batch_size = mt_cfg["batch_size"] # 한 번에 처리할 문단 수
    split_sentences = mt_cfg.get("split_sentences", True)
    records = []

    for start in range(0, len(examples), batch_size):
        batch = examples[start : start + batch_size]
        structures = [split_segments(e["source"], split_sentences) for e in batch]
        segments = [s for lines in structures for line in lines for s in line] # 배치 전체의 문장을 한 줄로 펼침

        translations, segment_truncated, segment_stopped, batch_ms = translate_fn(segments)

        cursor = 0
        for example, lines in zip(batch, structures):
            n = sum(len(line) for line in lines)
            outputs = iter(translations[cursor : cursor + n])
            hypothesis = "\n".join(" ".join(next(outputs) for _ in line) for line in lines) # 문장은 공백, 줄은 줄바꿈으로 복원
            records.append({
                "id": example["id"],
                "source": example["source"],
                "reference": example["reference"],
                "hypothesis": hypothesis,
                "latency_ms": round(batch_ms, 3), # batch_size > 1이면 배치 전체 시간
                "num_segments": n, # 문장 단위로 나눠 번역한 개수
                "source_truncated": any(segment_truncated[cursor : cursor + n]), # 한 문장이라도 잘렸으면 True
                "finish_reason": "stop" if all(segment_stopped[cursor : cursor + n]) else "length",
                **{k: example[k] for k in TAG_COLUMNS},
            })
            cursor += n

    return records


if __name__ == "__main__":
    device = resolve_device()
    logger.info(f"device: {device}")
    config = load_config("config/config.yaml")
    test_set = config["data"]["choice_test_set"]
    suffix = "" if test_set == "in_domain" else f"-{test_set}"
    ed_cfg = config["model"]["encoder_decoder"]
    dir_cfg = ed_cfg["directions"][config["data"]["direction"]]
    mt_cfg = ed_cfg["inference"]
    set_seed(config["seed"])
    
    model_name = f"{dir_cfg['output_dir']}/final" if mt_cfg["finetuned"] else dir_cfg["base_model"] # Hub 이름 또는 파인튜닝 결과 폴더
    revision = None if mt_cfg["finetuned"] else dir_cfg["revision"]
    strategy = "greedy" if mt_cfg["num_beams"] == 1 else "beam"
    run_id_path = Path(model_name) / "mlflow_run_id.txt"
    train_run_id = run_id_path.read_text().strip() if run_id_path.exists() else None # 파인튜닝 모델이면 학습 run ID가 있음
    method = "fine-tuned" if train_run_id else "pretrained"
    base_name = Path(model_name).parent.name if train_run_id else model_name.split("/")[-1].lower()
    run_tag = f"{base_name}-{strategy}" + suffix # e.g., opus-mt-ko-en-greedy / opus-mt-ko-en-ft-beam-ood (위키 test면 접미사 없음)
    
    """
    추론 엔진 설정(분기: HF, CTranslate2)
    """
    engine = mt_cfg.get("engine", "hf")
    if engine == "ct2": # CTranslate2 기반 추론일 경우
        import ctranslate2
        
        tokenizer = AutoTokenizer.from_pretrained(dir_cfg["base_model"], revision = dir_cfg["revision"])
        source_id_to_token = {idx: token for token, idx in tokenizer.encoder.items()} # {0: <unk>, ..., 100: "_합니다", ...} (tokenizer.encoder, 즉 vocab.json은 반대 방향인 {토큰: 번호} 형태의 vocab이라서 번호를 토큰으로 찾을 수 있게 만든 것. 토크나이저에 '번호 -> 한국어 토큰'방향의 표가 없어서 따로 만들어줘야함)
        translator = ctranslate2.Translator(
            mt_cfg["ct2_dir"],
            device = "cpu", # 어차피 E-D 모델은 CPU환경을 상정했으므로 device = device가 아닌 device = "cpu"로 지정
            compute_type = mt_cfg["ct2_compute_type"],
            intra_threads = mt_cfg["ct2_threads"]
        )
        translate_fn = partial(
            ct2_translate,
            translator,
            tokenizer,
            source_id_to_token,
            device = "cpu",
            mt_cfg = mt_cfg,
        )
        param_stats = {} # CT2 모델은 torch파라미터가 없으므로 따로 만들어서 담아줘야함
        run_tag = f"{base_name}-ct2-{mt_cfg['ct2_compute_type']}-{strategy}" + suffix
    
    else: # 일반 HF 기반 추론일 경우
        tokenizer = AutoTokenizer.from_pretrained(model_name, revision = revision)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, revision = revision).to(device)
        model.eval()
        param_stats = {
            "num_params": count_parameters(model)["num_params"],
                    "num_trainable_params": count_parameters(model)["num_params"] if train_run_id else 0, # 전체 파인튜닝이면 모든 파라미터를 학습
        }
        logger.info(f"# of model param: {param_stats['num_params']:,}")
        translate_fn = partial(
            hf_translate, 
            model, 
            tokenizer,
            device = device,
            mt_cfg = mt_cfg
        )

    examples = get_eval_examples(config, mt_cfg["sample_size"])
    use_comet = "--no-comet" not in sys.argv
    length_bins = get_length_bins(config) # 원문 길이 구간 경계 (RNN·LLM 평가와 공유)

    reset_peak_vram(device)
    start_time = time.time()
    records = generate_predictions(model, tokenizer, examples, device, mt_cfg)
    elapsed = time.time() - start_time # 디코딩 시간만 측정 (저장·평가 제외)
    peak_vram_mb = get_peak_vram_mb(device)
    if peak_vram_mb is not None:
        logger.info(f"Peak VRAM: {peak_vram_mb:.1f} MB")

    latency_stats = summarize_latency([r["latency_ms"] for r in records])
    throughput = len(records) / elapsed # 초당 문장 처리 수
    logger.info(f"Latency p50 = {latency_stats['latency_p50_ms']:.1f} ms, p95 = {latency_stats['latency_p95_ms']:.1f} ms, throughput = {throughput:.2f} 문장/초")

    metrics = evaluate(records, get_target_lang(config), use_comet = use_comet) # use_comet이면 records에 문장별 COMET 점수도 추가됨
    truncated_rate = sum(r["finish_reason"] == "length" for r in records) / len(records)
    source_truncated_rate = sum(r["source_truncated"] for r in records) / len(records)
    logger.info(
        f"Test 평가 결과({run_tag}): " + ", ".join(f"{k} = {v:.4f}" for k, v in metrics.items())
        + f", 출력 잘림 비율 = {truncated_rate:.1%}, 입력 잘림 비율 = {source_truncated_rate:.1%}"
    )
    length_breakdown = evaluate_by_length(records, length_bins, get_target_lang(config))
    logger.info(format_length_breakdown(length_breakdown))

    predictions_path = f"outputs/predictions/{run_tag}.jsonl"
    save_predictions(records, predictions_path) # 평가 후 저장 → 문장별 COMET 점수까지 포함


    """
    MLflow 세팅
    """
    mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
    mlflow.set_experiment(ed_cfg["mlflow_experiment"])
    with mlflow.start_run(
        run_name = f"eval-{run_tag}",
        parent_run_id = train_run_id, # 파인튜닝 모델은 학습 run의 자식으로 (LoRA와 같은 구조)
        tags = {
            "run_type": "eval",
            "model_family": "mini-transformer",
            "method": method, # scratch / pretrained / fine-tuned / zero-shot / lora
            "decoding": strategy,
            "model_name": model_name,
            "test_set": test_set, # in_domain(위키 test) / ood(구어체)
            "engine": engine,
        },
    ):
        mlflow.log_params({
            "model_name": model_name,
            "sample_size": mt_cfg["sample_size"],
            "batch_size": mt_cfg["batch_size"],
            "max_length": mt_cfg["max_length"],
            "split_sentences": mt_cfg.get("split_sentences", True),
            "use_comet": use_comet,
            "length_bins": length_bins,
            "transformers_version": transformers.__version__,
            **{f"decode.{k}": v for k, v in get_generation_kwargs(mt_cfg).items()},
        })
        mlflow.log_metrics({
            "inference_time_sec": elapsed,
            **{f"test_{k}": v for k, v in metrics.items()}, # RNN·LLM 평가 run과 같은 이름
            **param_stats, # num_params, num_trainable_params
            **({"peak_vram_mb": peak_vram_mb} if peak_vram_mb is not None else {}), # cuda에서만 기록
            **latency_stats, # latency_p50_ms, latency_p95_ms, latency_mean_ms
            "throughput_sent_per_sec": throughput,
            "truncated_rate": truncated_rate, # LLM과 같은 이름: 출력이 max_new_tokens에서 잘린 비율
            "source_truncated_rate": source_truncated_rate,
            **flatten_length_metrics(length_breakdown), # test_chrf/len_201-300 등
        })
        mlflow.log_dict(length_breakdown, "length_breakdown.json") # 구간별 전체 표
        mlflow.log_artifact(predictions_path, artifact_path = "predictions")
    logger.info(f"Total Inference Time: {elapsed:.2f}초")
