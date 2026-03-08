import argparse
import json
import re

import pandas as pd
from datasets import Dataset


_SID_TOKEN_RE = re.compile(r"<([abc])_\d+>")


def _sid_tokens_to_str(tokens: list[str]) -> str:
    return " ".join(tokens)


def _build_student_prompt(category: str, history_titles: list[str]) -> list[dict]:
    items = "\n".join([f"- {t}" for t in history_titles])
    text = (
        "You are a recommender system.\n"
        f"Task: Predict the SID of the next {category} item the user will interact with.\n\n"
        "User history (titles):\n"
        f"{items}\n\n"
        "Return only the SID tokens separated by spaces, in the format: <a_*> <b_*> <c_*>"
    )
    return [{"role": "user", "content": text}]


def _build_teacher_prompt(category: str, history_titles: list[str], target_sid: str, target_desc: str) -> list[dict]:
    items = "\n".join([f"- {t}" for t in history_titles])
    text = (
        "You are a recommender system.\n"
        f"Task: Predict the SID of the next {category} item the user will interact with.\n\n"
        "User history (titles):\n"
        f"{items}\n\n"
        "This is an example of the correct target SID and its description:\n"
        f"Target SID: {target_sid}\n"
        f"Target description: {target_desc}\n\n"
        "Now predict the SID. Return only the SID tokens separated by spaces, in the format: <a_*> <b_*> <c_*>"
    )
    return [{"role": "user", "content": text}]


def _row_to_history_titles(row) -> list[str]:
    raw = row.get("history_item_title")
    if isinstance(raw, str):
        titles = eval(raw)
    else:
        titles = raw
    if not isinstance(titles, list):
        return []
    return [str(x).strip() for x in titles if str(x).strip()]


def _clean_desc(s: str, max_chars: int) -> str:
    s = "" if s is None else str(s)
    s = re.sub(r"\s+", " ", s).strip()
    if max_chars is not None and max_chars > 0:
        return s[:max_chars]
    return s


def build_dataset(df: pd.DataFrame, category: str, sid_index: dict, item_meta: dict, max_desc_chars: int) -> Dataset:
    rows = []
    for _, row in df.iterrows():
        item_id = str(row["item_id"])
        sid_tokens = sid_index.get(item_id)
        if not sid_tokens:
            continue
        sid_str = _sid_tokens_to_str([str(t) for t in sid_tokens])

        meta = item_meta.get(item_id, {})
        title = _clean_desc(meta.get("title", ""), max_desc_chars)
        desc = _clean_desc(meta.get("description", ""), max_desc_chars)
        brand = _clean_desc(meta.get("brand", ""), max_desc_chars)

        target_desc = " | ".join([x for x in [title, desc, brand] if x])

        history_titles = _row_to_history_titles(row)
        if not history_titles:
            continue

        rows.append(
            {
                "prompt": _build_student_prompt(category, history_titles),
                "teacher_prompt": _build_teacher_prompt(category, history_titles, sid_str, target_desc),
                "gold_sid": sid_str,
                "item_id": item_id,
            }
        )

    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", type=str, required=True)
    ap.add_argument("--eval_csv", type=str, required=True)
    ap.add_argument("--sid_index_path", type=str, required=True)
    ap.add_argument("--item_meta_path", type=str, required=True)
    ap.add_argument("--category", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--max_train_samples", type=int, default=None)
    ap.add_argument("--max_eval_samples", type=int, default=None)
    ap.add_argument("--max_desc_chars", type=int, default=512)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    with open(args.sid_index_path, "r", encoding="utf-8") as f:
        sid_index = json.load(f)
    with open(args.item_meta_path, "r", encoding="utf-8") as f:
        item_meta = json.load(f)

    train_df = pd.read_csv(args.train_csv)
    eval_df = pd.read_csv(args.eval_csv)

    if args.max_train_samples is not None:
        train_df = train_df.sample(n=min(args.max_train_samples, len(train_df)), random_state=args.seed)
    if args.max_eval_samples is not None:
        eval_df = eval_df.sample(n=min(args.max_eval_samples, len(eval_df)), random_state=args.seed)

    train_ds = build_dataset(train_df, args.category, sid_index, item_meta, args.max_desc_chars).shuffle(seed=args.seed)
    eval_ds = build_dataset(eval_df, args.category, sid_index, item_meta, args.max_desc_chars)

    train_ds.save_to_disk(f"{args.output_dir}/train")
    eval_ds.save_to_disk(f"{args.output_dir}/test")


if __name__ == "__main__":
    main()