# MiniOneRec × Self-Distillation 本地流程记录（2026-03-08）

## 1) 环境激活

```bash
source /mnt/bn/pistis/xinyu/hf/minionerec/.venv/bin/activate
```

如需临时禁用 wandb（避免 API key 报错）：

```bash
export WANDB_MODE=disabled
unset WANDB_API_KEY
```

## 2) 多卡 SFT（Industrial）

```bash
cd /opt/tiger/pistis_private/MiniOneRec

export CUDA_VISIBLE_DEVICES=0,1,2,3
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$(python -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()")
echo "Using MASTER_PORT=$MASTER_PORT"

bash run_sft_industrial.sh
```

Checkpoint 保存位置：
- 脚本的 `OUTPUT_DIR`（可通过环境变量覆盖）
- 训练结束会额外保存一份到：`${OUTPUT_DIR}/final_checkpoint/`

## 3) 构造 Self-Distillation train/test 数据（参考 GSM8K schema）

```bash
cd /opt/tiger/pistis_private/MiniOneRec

python sdft_build_dataset.py \
  --train_csv ./data/Amazon/train/Industrial_and_Scientific_5_2016-10-2018-11.csv \
  --eval_csv  ./data/Amazon/valid/Industrial_and_Scientific_5_2016-10-2018-11.csv \
  --sid_index_path ./data/Amazon/index/Industrial_and_Scientific.index.json \
  --item_meta_path  ./data/Amazon/index/Industrial_and_Scientific.item.json \
  --category Industrial_and_Scientific \
  --output_dir /mnt/bn/pistis/xinyu/hf/minionerec/sdft_data_industrial
```

输出目录：
- `/mnt/bn/pistis/xinyu/hf/minionerec/sdft_data_industrial/train`
- `/mnt/bn/pistis/xinyu/hf/minionerec/sdft_data_industrial/test`

## 4) Self-Distillation 数据结构（Schema）

每条样本字段：
- `prompt`: `List[{role, content}]`，student 输入（不包含 target SID）
- `teacher_prompt`: `List[{role, content}]`，teacher 输入（包含 target SID + 语义描述/理解）
- `gold_sid`: `str`，形如 `"<a_*> <b_*> <c_*>"`
- `item_id`: `str`，目标 item id（便于 debug）

快速检查：

```bash
python - <<'PY'
from datasets import load_from_disk
DATA_DIR = "/mnt/bn/pistis/xinyu/hf/minionerec/sdft_data_industrial"
train = load_from_disk(f"{DATA_DIR}/train")
test = load_from_disk(f"{DATA_DIR}/test")
print("train size:", len(train))
print("test  size:", len(test))
print("train features:", train.features)
print("example keys:", train[0].keys())
print("example gold_sid:", train[0]["gold_sid"])
print("example prompt:", train[0]["prompt"])
print("example teacher_prompt:", train[0]["teacher_prompt"])
PY
```

## 5) Self-Distillation 训练命令示例（Industrial）

### 5.1 学生生成（student generate，推荐默认）

- 生成时只使用 `prompt`（不含 target SID），teacher 仅用于 KL 对齐；
- 适合作为“无泄露标签”的主线实验。

```bash
# 环境变量
source /mnt/bn/pistis/xinyu/hf/minionerec/.venv/bin/activate
export WANDB_MODE=disabled
unset WANDB_API_KEY

export CUDA_VISIBLE_DEVICES=0,1,2,3
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$(python -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()")

echo "MASTER_PORT=$MASTER_PORT"

# 学生生成的 SDFT（Reverse KL, alpha=0.5）
nohup python -m torch.distributed.run \
  --nproc_per_node=4 \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  /opt/tiger/pistis_private/MiniOneRec/train_sdft_sid.py \
  --model_name /mnt/bn/pistis/xinyu/hf/minionerec/outputs/sft_industrial_qwen2.5-1.5b/final_checkpoint \
  --output_dir /mnt/bn/pistis/xinyu/hf/minionerec/sdft_ckpt_industrial_student \
  --data_dir /mnt/bn/pistis/xinyu/hf/minionerec/sdft_data_industrial \
  --sid_index_path /opt/tiger/pistis_private/MiniOneRec/data/Amazon/index/Industrial_and_Scientific.index.json \
  --num_train_epochs 1 \
  --num_prompts_per_batch 32 \
  --max_prompt_length 1024 \
  --max_completion_length 64 \
  --min_completion_tokens 3 \
  --num_generations 8 \
  --metric ndcg \
  --metric_k 8 \
  --alpha 0.5 \
  --optim paged_adamw_8bit \
  --load_teacher_in_8bit \
  > sdft_student_gen.log 2>&1 &

echo $! > sdft_student_gen.pid
```

### 5.2 老师生成（teacher generate，调研用）

- 加 `--generate_from_teacher` 后：
  - 生成时使用 `teacher_prompt`（含 target SID + 描述）；
  - 但实际生成者仍是 student 模型，teacher 模型只用于 KL。
- 更适合做“teacher prompt 是否有帮助”的对比实验，不建议直接拿结果做线上。

```bash
source /mnt/bn/pistis/xinyu/hf/minionerec/.venv/bin/activate
export WANDB_MODE=disabled
unset WANDB_API_KEY

export CUDA_VISIBLE_DEVICES=4,5,6,7
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$(python -c "import socket; s=socket.socket(); s.bind(('',0)); print(s.getsockname()[1]); s.close()")

echo "MASTER_PORT=$MASTER_PORT"

nohup python -m torch.distributed.run \
  --nproc_per_node=4 \
  --master_addr=$MASTER_ADDR \
  --master_port=$MASTER_PORT \
  /opt/tiger/pistis_private/MiniOneRec/train_sdft_sid.py \
  --model_name /mnt/bn/pistis/xinyu/hf/minionerec/outputs/sft_industrial_qwen2.5-1.5b/final_checkpoint \
  --output_dir /mnt/bn/pistis/xinyu/hf/minionerec/sdft_ckpt_industrial_teacher \
  --data_dir /mnt/bn/pistis/xinyu/hf/minionerec/sdft_data_industrial \
  --sid_index_path /opt/tiger/pistis_private/MiniOneRec/data/Amazon/index/Industrial_and_Scientific.index.json \
  --num_train_epochs 1 \
  --num_prompts_per_batch 32 \
  --max_prompt_length 1024 \
  --max_completion_length 64 \
  --min_completion_tokens 3 \
  --num_generations 8 \
  --metric ndcg \
  --metric_k 8 \
  --alpha 0.5 \
  --optim paged_adamw_8bit \
  --load_teacher_in_8bit \
  --generate_from_teacher \
  > sdft_teacher_gen.log 2>&1 &

echo $! > sdft_teacher_gen.pid
```

## 6) 常用参数说明（SDFT 特有）

- `--num_prompts_per_batch`：等价于 GRPO 里的 `gradient_accumulation_steps`，在本脚本中固定 `per_device_train_batch_size=1`，所以：
  - 有效 batch size ≈ `world_size * num_prompts_per_batch`（例如 4 卡、32 → 每 step ~128 个 prompt）。
- `--num_generations`：每个 prompt 采样多少条 completion（用于构造 ranking reward）。
- `--metric` / `--metric_k`：
  - `metric=hr` 或 `ndcg`，基于 `gold_sid` 与生成 SID 完全匹配的 ranking 奖励；
  - `metric_k=8` 表示 top-8 内命中才算正样本。
- `--alpha`：Generalized JS / Forward/Reverse KL 插值系数：
  - `alpha=0`：等价于 Forward KL（向 teacher 靠拢较多）；
  - `alpha=1`：等价于 Reverse KL（更偏向 on-policy / student 分布）；
  - `alpha=0.5`：GJSD，对 teacher / student 对称。
- `--generate_from_teacher`：
  - 不加：student 用 `prompt` 生成；
  - 加上：student 用 `teacher_prompt` 生成（带 target 示例），适合做 upper-bound 对比。
- `--enable_reasoning`：
  - 默认关闭，prompt 末尾是 “Return only the SID tokens ...”；
  - 打开后，prompt 末尾改为 “First explain your reasoning ... Then, in the last line, output only the SID ...”，
    同时 reward 只从最后一行抽 `<a_*> <b_*> <c_*>`，避免 reasoning 干扰。
- `--min_completion_tokens`：
  - 通过 `generation_kwargs.min_new_tokens` 强制最少生成几个 token，防止模型直接输出 `<eos>` 导致空 completion。

## 7) Debug 与日志观察

- 打印 reward 细节：

  ```bash
  export DEBUG_REWARD=1
  ```

  在 SDFT 训练日志中会看到类似：

  ```python
  {"metric": "ndcg", "k": 8, "gold": "<a_108> <b_114> <c_7>", "preds": ["<a_73> <b_56> <c_30>", ...], "rank": None, "score": 0.0}
  ```

  - `gold`：当前 group 的目标 SID；
  - `preds`：同一 prompt 下的多条生成（长度=`num_generations`）；
  - `rank`：`preds` 中第一个与 `gold` 完全相同的索引（找不到则为 `None`）；
  - `score`：根据 `metric` 计算的奖励值（大多数 early step 可能是 0）。

- 打印 prompt/completion 样本：
  - 在 `train_sdft_sid.py` 中已打开 `DistilConfig(log_completions=True, num_completions_to_print=8)`；
  - 训练时会周期性在 log 中展示若干条：
    - `prompt`：student 侧的输入文本；
    - `completion`：对应生成的 SID（或 reasoning + SID）；
    - `rewards.main` / `advantages`：对应的奖励和 advantage。

- 常见现象：
  - **reward 长时间为 0**：
    - 原因多为 exact match 太难（生成的 SID 几乎从不和 `gold_sid` 完全一致）；
    - 可通过更长时间训练或尝试 position reward 等更 dense 的奖励缓解。
  - **completion 只有 SID 没有 reasoning**：
    - 当前 SFT teacher 未在 CoT 格式上训练；
    - 即使加了 `--enable_reasoning`，模型也可能优先保持 “只输出 SID” 的旧习惯，需要额外 SFT/RL 数据显式训练 reasoning。
```