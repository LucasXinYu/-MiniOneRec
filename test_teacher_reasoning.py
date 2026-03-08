import torch
from datasets import load_from_disk
from transformers import AutoModelForCausalLM, AutoTokenizer

from train_sdft_sid import _extract_sid_tokens, _completion_to_text

MODEL_NAME = "/mnt/bn/pistis/xinyu/hf/minionerec/outputs/sft_industrial_qwen2.5-1.5b/final_checkpoint"
DATA_DIR = "/mnt/bn/pistis/xinyu/hf/minionerec/sdft_data_industrial"
NUM_SAMPLES = 10  # 抽 10 条

REASONING_PHRASE_ORIG = "Return only the SID tokens separated by spaces, in the format: <a_*> <b_*> <c_*>"
REASONING_PHRASE_NEW = (
    "First explain your reasoning step by step based on the user's history. "
    "Then, in the last line, output only the SID tokens separated by spaces, in the format: <a_*> <b_*> <c_*>"
)


def add_reasoning_to_msgs(msgs):
    """仿照 train_sdft_sid.py 里的 add_reasoning，对 teacher_prompt 注入 reasoning 指令。"""
    if isinstance(msgs, list) and msgs and isinstance(msgs[0], dict):
        content = str(msgs[0].get("content", ""))
        if REASONING_PHRASE_ORIG in content:
            content = content.replace(REASONING_PHRASE_ORIG, REASONING_PHRASE_NEW)
        else:
            content = content.rstrip() + "\n\n" + REASONING_PHRASE_NEW
        return [{"role": "user", "content": content}]
    return msgs


def main():
    # 1. 加载数据
    dataset = load_from_disk(f"{DATA_DIR}/test")

    # 2. 加载 teacher 模型和 tokenizer
    dtype = torch.bfloat16 if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model.eval()

    for i in range(NUM_SAMPLES):
        ex = dataset[i]
        teacher_prompt = ex["teacher_prompt"]
        gold_sid = ex["gold_sid"]

        # 3. 注入 reasoning 指令
        teacher_prompt_reasoning = add_reasoning_to_msgs(teacher_prompt)

        # 4. 用 chat template 拼成纯文本，再用 tokenizer 得到 input_ids + attention_mask
        # 4. 用 chat template 拼成纯文本，再用 tokenizer 得到 input_ids + attention_mask
        chat_text = tokenizer.apply_chat_template(
            teacher_prompt_reasoning,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = tokenizer(chat_text, return_tensors="pt").to(model.device)

        input_len = inputs["input_ids"].shape[-1]

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=128,
                min_new_tokens=3,          # ★ 和训练时的 --min_completion_tokens 对齐
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )

        full_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        gen_tokens = outputs[0][input_len:]
        gen_text = tokenizer.decode(gen_tokens, skip_special_tokens=True)

        pred_sid = " ".join(_extract_sid_tokens(gen_text)).strip()

        print("=" * 80)
        print(f"[sample {i}] gold_sid: {gold_sid}")
        print("\n[teacher_prompt + reasoning 指令] (截断显示)")
        prompt_text = _completion_to_text(teacher_prompt_reasoning)
        if len(prompt_text) > 800:
            print(prompt_text[:800] + "...\n")
        else:
            print(prompt_text + "\n")

        print("[full decoded text (prompt + generation)] (截断显示)")
        if len(full_text) > 800:
            print(full_text[:800] + "...\n")
        else:
            print(full_text + "\n")

        print("[generation full text (only new tokens)]")
        print(repr(gen_text))  # 用 repr 看看是不是只有空串或空格
        print("\n[extracted pred_sid]")
        print(pred_sid if pred_sid else "<EMPTY>")
        print("[match_gold?]", pred_sid == str(gold_sid).strip())
        print("=" * 80)
        print()


if __name__ == "__main__":
    main()