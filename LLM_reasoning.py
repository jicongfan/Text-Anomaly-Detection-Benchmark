import argparse
import json
import random
import re
import time
from dataclasses import dataclass
from typing import List, Dict

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, classification_report
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from tqdm import tqdm, trange
from configs import osp
from tools import obj_load, generate_filename

DATA_DIR = ''
SAVE_DIR = ''

MODEL_DIR = {
    "mistral-7b": "",
    "llama3-8b": ""
}

# max context length
# mistral-7b: 32k
# llama-3-8b: 8k

@dataclass
class Sample:
    text: str
    label: int  # 0 = normal, 1 = abnormal


def get_text_data(dataset, normal_class=None):

    if dataset == 'dbpedia14' and normal_class is not None:
        data_dir = osp.join(DATA_DIR, f'{dataset}/processed/valid_data/{normal_class}')
    else:
        data_dir = osp.join(DATA_DIR, f'{dataset}/processed/valid_data')
    train_data = obj_load(osp.join(data_dir, 'train_data.list'))
    train_label = obj_load(osp.join(data_dir, 'train_label.list'))
    test_data = obj_load(osp.join(data_dir, 'test_data.list'))
    test_label = obj_load(osp.join(data_dir, 'test_label.list'))

    return train_data, train_label, test_data, test_label


def load_dataset(dataset, normal_class=None, num_train_normal_sample=1000, seed=42) -> List[Sample]:
    """
    Load dataset from two .list files:
      - data_path: one text sample per line
      - label_path: one label per line

    Example:
      train_data.list
        this is a normal sample
        this is another sample

      train_label.list
        0
        1
    """

    train_text, train_label, test_text, test_label = get_text_data(dataset, normal_class)

    rng = random.Random(seed)
    rng.shuffle(train_text)

    train_text = train_text[:num_train_normal_sample]
    train_label = train_label[:num_train_normal_sample]

    test_text = np.array(test_text)
    test_label = np.array(test_label)
    test_normal = test_text[test_label == 0]
    test_abnormal = test_text[test_label == 1]

    rng.shuffle(test_normal)
    rng.shuffle(test_abnormal)

    test_normal = test_normal[:num_train_normal_sample]
    test_abnormal = test_abnormal[:num_train_normal_sample]

    test_text = test_normal.tolist() + test_abnormal.tolist()
    test_label = [0] * len(test_normal) + [1] * len(test_abnormal)


    if len(train_text) != len(train_label):
        raise ValueError(
            f"Mismatch between number of train texts ({len(train_text)}) and labels ({len(train_label)})."
        )

    if len(test_text) != len(test_label):
        raise ValueError(
            f"Mismatch between number of test texts ({len(test_text)}) and labels ({len(test_label)})."
        )

    # ==========================================
    # only for 20newsgroups on Llama3-8b
    # valid_train_text = []
    # valid_train_label = []
    # for e, l in zip(train_text, train_label):
    #     if len(e.split(' ')) < 700:
    #         valid_train_text.append(e)
    #         valid_train_label.append(l)
    
    # valid_test_text = []
    # valid_test_label = []
    # for e, l in zip(test_text, test_label):
    #     if len(e.split(' ')) < 700:
    #         valid_test_text.append(e)
    #         valid_test_label.append(l)

    # train_text = valid_train_text
    # test_text = valid_test_text
    # train_label = valid_test_label
    # test_label = valid_test_label
    # ==========================================

    
    train_data = []

    for i, (text, label) in enumerate(zip(train_text, train_label)):
        text = text.strip()

        train_data.append(Sample(text=text, label=label))
    
    test_data = []
    for i, (text, label) in enumerate(zip(test_text, test_label)):
        text = text.strip()

        test_data.append(Sample(text=text, label=label))
    
    
    print(f'data info [{dataset}] =================')
    print(f'train set: {len(train_data)}')
    print(f'test set: {len(test_data)}')
    print(f'============================')

    return train_data, test_data

def build_model(model_name: str, use_4bit: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if use_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            device_map="auto",
        )
    else:
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )

    model.eval()
    return tokenizer, model


def get_model_device(model) -> torch.device:
    if hasattr(model, "device"):
        return model.device
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def sample_k_normal_examples(normal_pool: List[str], k: int, rng: random.Random) -> List[str]:
    if len(normal_pool) < k:
        raise ValueError(f"Not enough normal samples. Need k={k}, but got {len(normal_pool)}.")
    return rng.sample(normal_pool, k)


def build_multi_query_messages(normal_examples: List[str], query_texts: List[str]) -> List[Dict[str, str]]:
    """
    One shared prompt:
    - one instruction
    - one set of normal references
    - multiple query texts
    - one anomaly score per query
    """
    user_prompt = (
        "You are an expert in unsupervised text anomaly detection.\n"
        "You will be given several normal reference samples and multiple query texts.\n"
        "For each query text, output an anomaly score between 0 and 1.\n\n"

        "Anomaly score definition:\n"
        "- 0.0 = completely normal, highly consistent with the reference samples\n"
        "- 1.0 = definitely abnormal, clearly inconsistent with the reference samples\n"
        "- Higher score means more abnormal\n\n"

        "A query should receive a higher anomaly score if it shows any noticeable deviation in:\n"
        "- topic or domain\n"
        "- intent or behavior\n"
        "- wording or style\n"
        "- semantic meaning\n"
        "- logical consistency\n"
        "- distribution compared with the normal samples\n\n"

        "Output format:\n"
        "- Output exactly one score for each query.\n"
        "- Each output line must be in the format: [Query i] <score>\n"
        "- Do not output any explanation.\n"
        "- Example:\n"
        "[Query 1] 0.12\n"
        "[Query 2] 0.83\n"
        "[Query 3] 0.47\n\n"

        "Here are the normal reference samples:\n\n"
    )

    for i, ex in enumerate(normal_examples, start=1):
        user_prompt += f"[Normal Sample {i}]\n{ex}\n\n"

    user_prompt += "Here are the query texts:\n\n"
    for i, q in enumerate(query_texts, start=1):
        user_prompt += f"[Query {i}]\n{q}\n\n"

    user_prompt += "Output the anomaly scores now."

    return [
        {"role": "user", "content": user_prompt}
    ]


def parse_multi_scores(text: str, num_queries: int, default: float = 0.5) -> List[float]:
    """
    Parse outputs like:
    [Query 1] 0.12
    [Query 2] 0.83
    """
    scores = [default] * num_queries
    lines = text.strip().splitlines()
    pattern = re.compile(r"\[Query\s+(\d+)\]\s*([01](?:\.\d+)?|0?\.\d+)")

    for line in lines:
        match = pattern.search(line.strip())
        if match is not None:
            idx = int(match.group(1)) - 1
            score = float(match.group(2))
            if 0 <= idx < num_queries:
                scores[idx] = max(0.0, min(1.0, score))

    return scores


@torch.inference_mode()
def predict_multi_queries_one_prompt(
    model,
    tokenizer,
    messages: List[Dict[str, str]],
    num_queries: int,
    threshold: float = 0.5,
    max_new_tokens: int = 256,
) -> List[Dict]:
    """
    One prompt contains multiple queries.
    """
    model_inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        return_tensors="pt",
    )

    device = get_model_device(model)
    model_inputs = model_inputs.to(device)

    start_time = time.perf_counter()

    generated = model.generate(
        model_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=0.0,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=True,
    )

    elapsed = time.perf_counter() - start_time

    new_tokens = generated[0, model_inputs.shape[1]:]
    decoded = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    scores = parse_multi_scores(decoded, num_queries=num_queries, default=0.5)
    avg_time = elapsed / max(num_queries, 1)

    results = []
    for score in scores:
        results.append(
            {
                "score_abnormal": score,
                "pred_label": 1 if score >= threshold else 0,
                "time_cost": avg_time,
                "raw_output": decoded,
            }
        )
    return results


def evaluate(
    model,
    tokenizer,
    train_data: List[Sample],
    test_data: List[Sample],
    k: int,
    query_batch_size: int,
    threshold: float,
    seed: int,
    num_prompt_trials: int = 1,
) -> Dict:
    """
    For each trial:
    - sample one shared set of k normal references for each query batch
    - pack multiple queries into one prompt
    - average anomaly scores across trials
    """
    rng = random.Random(seed)
    normal_pool = [x.text for x in train_data if x.label == 0]

    if len(normal_pool) < k:
        raise ValueError(f"Need at least {k} normal training samples, but only found {len(normal_pool)}.")

    all_trial_scores = []
    total_time_cost = 0.0

    for _ in range(num_prompt_trials):
        trial_scores = []

        for start in trange(0, len(test_data), query_batch_size):
            end = min(start + query_batch_size, len(test_data))
            batch_samples = test_data[start:end]
            query_texts = [sample.text for sample in batch_samples]

            normal_examples = sample_k_normal_examples(normal_pool=normal_pool, k=k, rng=rng)
            messages = build_multi_query_messages(normal_examples, query_texts)

            batch_results = predict_multi_queries_one_prompt(
                model=model,
                tokenizer=tokenizer,
                messages=messages,
                num_queries=len(batch_samples),
                threshold=threshold,
            )

            total_time_cost += sum(r["time_cost"] for r in batch_results)

            for result in batch_results:
                trial_scores.append(result["score_abnormal"])

        all_trial_scores.append(np.array(trial_scores, dtype=np.float64))

    aggregated_scores = np.mean(np.stack(all_trial_scores, axis=0), axis=0)
    aggregated_preds = (aggregated_scores >= threshold).astype(int)

    y_true = np.array([sample.label for sample in test_data], dtype=np.int64)
    y_pred = aggregated_preds
    y_score = aggregated_scores

    avg_time_cost = total_time_cost / max(len(test_data) * num_prompt_trials, 1)

    outputs = []
    for i, sample in enumerate(test_data):
        outputs.append(
            {
                "index": i,
                "text": sample.text,
                "label": int(sample.label),
                "pred_label": int(y_pred[i]),
                "score_abnormal": float(y_score[i]),
                "time_cost": float(avg_time_cost),
            }
        )

    metrics = {
        "num_test_samples": int(len(test_data)),
        "num_prompt_trials": int(num_prompt_trials),
        "k": int(k),
        "query_batch_size": int(query_batch_size),
        "threshold": float(threshold),
        "avg_time_cost": float(avg_time_cost),
        "total_time_cost": float(total_time_cost),
    }

    if len(np.unique(y_true)) == 2:
        metrics["auroc"] = float(roc_auc_score(y_true, y_score))
        metrics["auprc"] = float(average_precision_score(y_true, y_score))
    else:
        metrics["auroc"] = None
        metrics["auprc"] = None

    metrics["classification_report"] = classification_report(
        y_true,
        y_pred,
        digits=4,
        output_dict=False,
    )

    return {
        "metrics": metrics,
        "outputs": outputs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="imdb")
    parser.add_argument("--model_name", type=str, default="mistralai/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--normal_class", type=str, default=None)
    parser.add_argument("--k", type=int, default=5, help="Number of normal samples in the shared prompt.")
    parser.add_argument("--query_batch_size", type=int, default=4, help="Number of query texts in one prompt.")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num_prompt_trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--save_path", type=str, default="results_unsup_text_ad_shared_prompt.json")
    args = parser.parse_args()

    print("Loading data...")
    train_data, test_data = load_dataset(args.dataset, normal_class=args.normal_class)

    print("Loading model...")
    tokenizer, model = build_model(
        model_name=MODEL_DIR[args.model_name],
        use_4bit=args.use_4bit,
    )

    print("Evaluating...")
    results = evaluate(
        model=model,
        tokenizer=tokenizer,
        train_data=train_data,
        test_data=test_data,
        k=args.k,
        query_batch_size=args.query_batch_size,
        threshold=args.threshold,
        seed=args.seed,
        num_prompt_trials=args.num_prompt_trials,
    )

    print("\n===== Evaluation Metrics =====")
    for key, value in results["metrics"].items():
        if key != "classification_report":
            print(f"{key}: {value}")

    print("\n===== Classification Report =====")
    print(results["metrics"]["classification_report"])

    if args.use_4bit:
        args.save_path = osp.join(SAVE_DIR, generate_filename('.json', *[args.model_name, args.dataset, str(args.k), str(args.query_batch_size), str(args.normal_class), '4bit'], timestamp=True))
    else:
        args.save_path = osp.join(SAVE_DIR, generate_filename('.json', *[args.model_name, args.dataset, str(args.k), str(args.query_batch_size), str(args.normal_class)], timestamp=True))

    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


    print(f"\nSaved detailed results to: {args.save_path}")


if __name__ == "__main__":
    main()