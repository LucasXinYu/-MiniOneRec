import argparse
import json
import math
import os
import re
import sys

import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

sys.path.append("/opt/tiger/pistis_private/self-distillation")
from distil_config import DistilConfig
from distil_trainer import DistilTrainer


_SID_TOKEN_RE = re.compile(r"<[abc]_\d+>")


def _load_sid_tokens(index_path: str) -> list[str]:
    with open(index_path, "r", encoding="utf-8") as f:
        indices = json.load(f)
    tokens = set()
    for v in indices.values():
        for t in v:
            tokens.add(str(t))
    return sorted(tokens)


def _ensure_padding_token(tokenizer):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id


def _extract_sid_tokens(text: str) -> list[str]:
    if text is None:
        return []
    s = str(text)
    lines = s.splitlines()
    last = lines[-1] if lines else s
    toks = _SID_TOKEN_RE.findall(last)
    if len(toks) >= 3:
        return toks[:3]
    return toks


def _completion_to_text(x) -> str:
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        parts = []
        for m in x:
            if isinstance(m, dict) and "content" in m:
                parts.append(str(m["content"]))
        return "\n".join(parts)
    return "" if x is None else str(x)


def make_sid_rank_reward_func(num_generations: int, k: int, metric: str):
    metric = str(metric).strip().lower()
    if metric not in {"hr", "ndcg"}:
        raise ValueError(f"Unsupported metric: {metric}. Use 'hr' or 'ndcg'.")

    if num_generations is None or int(num_generations) <= 0:
        raise ValueError("num_generations must be a positive integer")
    if k is None or int(k) <= 0:
        raise ValueError("k must be a positive integer")

    num_generations = int(num_generations)
    k = int(k)

    def reward_func(completions, gold_sid, **kwargs):
        debug = os.getenv("DEBUG_REWARD", "0") == "1"
        rewards = [0.0 for _ in range(len(completions))]

        n = len(completions)
        for start in range(0, n, num_generations):
            end = min(start + num_generations, n)
            group = completions[start:end]

            gold = "" if start >= len(gold_sid) or gold_sid[start] is None else str(gold_sid[start]).strip()
            preds = [" ".join(_extract_sid_tokens(_completion_to_text(c))).strip() for c in group]

            rank = None
            if gold != "":
                for i, p in enumerate(preds):
                    if p == gold and p != "":
                        rank = i
                        break

            hit = rank is not None and rank < k
            if metric == "hr":
                score = 1.0 if hit else 0.0
            else:
                if hit:
                    score = (1.0 / math.log(rank + 2.0)) / (1.0 / math.log(2.0))
                else:
                    score = 0.0

            for j in range(start, end):
                rewards[j] = float(score)

            if debug and start == 0:
                preview = {
                    "metric": metric,
                    "k": k,
                    "gold": gold,
                    "preds": preds[: min(5, len(preds))],
                    "rank": rank,
                    "score": float(score),
                }
                print(preview)

        return rewards

    reward_func.__name__ = f"sid_{metric}_at_{k}"
    return reward_func


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--data_dir", type=str, required=True)
    p.add_argument("--sid_index_path", type=str, required=True)

    p.add_argument("--learning_rate", type=float, default=2e-5)
    p.add_argument("--num_train_epochs", type=int, default=1)
    p.add_argument("--num_prompts_per_batch", type=int, default=32)
    p.add_argument("--max_prompt_length", type=int, default=1024)
    p.add_argument("--max_completion_length", type=int, default=64)
    p.add_argument(
        "--min_completion_tokens",
        type=int,
        default=0,
        help="If > 0, enforce a minimum number of generated tokens (passed as generation_kwargs.min_new_tokens).",
    )

    p.add_argument(
        "--optim",
        type=str,
        default="paged_adamw_8bit",
        help="Optimizer to use (TrainingArguments.optim). 'paged_adamw_8bit' reduces memory; fallback: 'adamw_torch'.",
    )
    p.add_argument(
        "--load_teacher_in_8bit",
        action="store_true",
        help="Load ref/teacher model in 8-bit to reduce VRAM usage (recommended for multi-GPU DDP).",
    )

    p.add_argument("--eval_steps", type=int, default=100)
    p.add_argument(
        "--per_device_eval_batch_size",
        type=int,
        default=0,
        help="Per-device eval batch size. If 0, defaults to num_generations.",
    )

    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--metric", type=str, default="ndcg", choices=["hr", "ndcg"])
    p.add_argument("--metric_k", type=int, default=10)

    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--generate_from_teacher", action="store_true")
    p.add_argument("--use_vllm", action="store_true")
    p.add_argument("--enable_reasoning", action="store_true")

    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    train_dataset = load_from_disk(f"{args.data_dir}/train")
    eval_dataset = load_from_disk(f"{args.data_dir}/test")

    if args.enable_reasoning:
        def add_reasoning(ex):
            def transform(msgs):
                if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict):
                    content = str(msgs[0].get("content", ""))
                    phrase = "Return only the SID tokens separated by spaces, in the format: <a_*> <b_*> <c_*>"
                    if phrase in content:
                        content = content.replace(
                            phrase,
                            "First explain your reasoning step by step based on the user's history. Then, in the last line, output only the SID tokens separated by spaces, in the format: <a_*> <b_*> <c_*>",
                        )
                    else:
                        content = content.rstrip() + "\n\nFirst explain your reasoning step by step based on the user's history. Then, in the last line, output only the SID tokens separated by spaces, in the format: <a_*> <b_*> <c_*>"
                    return [{"role": "user", "content": content}]
                return msgs

            ex["prompt"] = transform(ex["prompt"])
            if "teacher_prompt" in ex:
                ex["teacher_prompt"] = transform(ex["teacher_prompt"])
            return ex

        train_dataset = train_dataset.map(add_reasoning)
        eval_dataset = eval_dataset.map(add_reasoning)

    dtype = torch.bfloat16 if torch.cuda.is_available() else None

    try:
        model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype, trust_remote_code=True)
        teacher_model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=dtype, trust_remote_code=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=dtype, trust_remote_code=True)

    if args.load_teacher_in_8bit:
        quant = BitsAndBytesConfig(load_in_8bit=True)
        teacher_model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            quantization_config=quant,
            device_map={"": int(os.environ.get("LOCAL_RANK", "0"))},
            trust_remote_code=True,
        )
    else:
        teacher_model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=dtype, trust_remote_code=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    _ensure_padding_token(tokenizer)

    sid_tokens = _load_sid_tokens(args.sid_index_path)
    if sid_tokens:
        tokenizer.add_tokens(sid_tokens)
        model.resize_token_embeddings(len(tokenizer))
        teacher_model.resize_token_embeddings(len(tokenizer))

    per_device_eval_batch_size = args.per_device_eval_batch_size
    if per_device_eval_batch_size is None or int(per_device_eval_batch_size) <= 0:
        per_device_eval_batch_size = int(args.num_generations)

    reward_func = make_sid_rank_reward_func(
        num_generations=args.num_generations,
        k=args.metric_k,
        metric=args.metric,
    )

    generation_kwargs = None
    if args.min_completion_tokens is not None and int(args.min_completion_tokens) > 0:
        generation_kwargs = {"min_new_tokens": int(args.min_completion_tokens)}

    config = DistilConfig(
        seed=args.seed,
        alpha=args.alpha,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        per_device_eval_batch_size=int(per_device_eval_batch_size),
        num_generations=int(args.num_generations),
        use_vllm=bool(args.use_vllm),
        generation_kwargs=generation_kwargs,
        learning_rate=args.learning_rate,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        logging_steps=1,
        bf16=True if torch.cuda.is_available() else False,
        fp16=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=args.num_prompts_per_batch,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        num_train_epochs=args.num_train_epochs,
        save_steps=500,
        max_grad_norm=1,
        report_to="none",
        output_dir=args.output_dir,
        log_completions=True,
        num_completions_to_print=8,
        sync_ref_model=not bool(args.load_teacher_in_8bit),
        ref_model_sync_steps=1,
        ref_model_mixup_alpha=0.01,
        vllm_importance_sampling_correction=True,
        num_loss_tokens_to_skip=0,
        optim=str(args.optim),
        ddp_find_unused_parameters=False,
        generate_from_teacher=args.generate_from_teacher,
    )

    trainer = DistilTrainer(
        model=model,
        ref_model=teacher_model,
        reward_funcs=[reward_func],
        args=config,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    trainer.train()


if __name__ == "__main__":
    main()