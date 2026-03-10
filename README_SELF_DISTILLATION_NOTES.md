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

评测结果（k = [1, 3, 5, 10, 20, 50]）：

- Base model
  - NDCG: [0.0002206, 0.0002206, 0.0004863, 0.00116233, 0.0016579, 0.00289139]
  - HR:   [0.0002206, 0.0002206, 0.00088242, 0.00308846, 0.0050739, 0.01147143]
- SFT model
  - NDCG: [0.06750496, 0.08310446, 0.0883443, 0.09747155, 0.10529028, 0.11556235]
  - HR:   [0.06750496, 0.0941981, 0.10699316, 0.13545114, 0.16655636, 0.21839841]

评测结果（k = [1, 3, 5, 10, 20, 50]）：

- Base model
  - NDCG: [0.0002206, 0.0002206, 0.0004863, 0.00116233, 0.0016579, 0.00289139]
  - HR:   [0.0002206, 0.0002206, 0.00088242, 0.00308846, 0.0050739, 0.01147143]
- SFT model
  - NDCG: [0.06750496, 0.08310446, 0.0883443, 0.09747155, 0.10529028, 0.11556235]
  - HR:   [0.06750496, 0.0941981, 0.10699316, 0.13545114, 0.16655636, 0.21839841]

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

## 3.10) 运行记录（2026-03-10，后续 evaluate 用）

- student generate（no reasoning, Reverse KL / alpha=1.0）
  - 输出模型目录：`/mnt/bn/pistis/xinyu/hf/minionerec/sdft_ckpt_industrial_student_no_reasoning_reversekl`

  ```bash
  nohup python -m torch.distributed.run \
    --nproc_per_node=4 \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    /opt/tiger/pistis_private/MiniOneRec/train_sdft_sid.py \
    --model_name /mnt/bn/pistis/xinyu/hf/minionerec/outputs/sft_industrial_qwen2.5-1.5b/final_checkpoint \
    --output_dir /mnt/bn/pistis/xinyu/hf/minionerec/sdft_ckpt_industrial_student_no_reasoning_reversekl \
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
    --alpha 1.0 \
    --optim paged_adamw_8bit \
    --load_teacher_in_8bit \
    > sdft_student_gen_no_reasoning_reverse_kl.log 2>&1 &

  echo $! > sdft_student_gen_no_reasoning.pid
  ```

- epoch=5（no reasoning）两组对比（后续 evaluate 用）
  - student generate 输出模型目录：`/mnt/bn/pistis/xinyu/hf/minionerec/sdft_ckpt_industrial_student_no_reasoning_epoch5`
  - teacher generate 输出模型目录：`/mnt/bn/pistis/xinyu/hf/minionerec/sdft_ckpt_industrial_teacher_no_reasoning_epoch5`

  student generate（不加 `--generate_from_teacher`）：

  ```bash
  nohup python -m torch.distributed.run \
    --nproc_per_node=4 \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    /opt/tiger/pistis_private/MiniOneRec/train_sdft_sid.py \
    --model_name /mnt/bn/pistis/xinyu/hf/minionerec/outputs/sft_industrial_qwen2.5-1.5b/final_checkpoint \
    --output_dir /mnt/bn/pistis/xinyu/hf/minionerec/sdft_ckpt_industrial_student_no_reasoning_epoch5 \
    --data_dir /mnt/bn/pistis/xinyu/hf/minionerec/sdft_data_industrial \
    --sid_index_path /opt/tiger/pistis_private/MiniOneRec/data/Amazon/index/Industrial_and_Scientific.index.json \
    --num_train_epochs 5 \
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
    > sdft_student_gen_no_reasoning_epoch5.log 2>&1 &
  ```

  teacher generate（加 `--generate_from_teacher`）：

  ```bash
  nohup python -m torch.distributed.run \
    --nproc_per_node=4 \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    /opt/tiger/pistis_private/MiniOneRec/train_sdft_sid.py \
    --model_name /mnt/bn/pistis/xinyu/hf/minionerec/outputs/sft_industrial_qwen2.5-1.5b/final_checkpoint \
    --output_dir /mnt/bn/pistis/xinyu/hf/minionerec/sdft_ckpt_industrial_teacher_no_reasoning_epoch5 \
    --data_dir /mnt/bn/pistis/xinyu/hf/minionerec/sdft_data_industrial \
    --sid_index_path /opt/tiger/pistis_private/MiniOneRec/data/Amazon/index/Industrial_and_Scientific.index.json \
    --num_train_epochs 5 \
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
    > sdft_teacher_gen_no_reasoning_epoch5.log 2>&1 &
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

## 6.1) Self-Distillation（student generate）中间 checkpoint 的离线评测

本次评测对象：
- Student SDFT：`/mnt/bn/pistis/xinyu/hf/minionerec/sdft_ckpt_industrial_student/checkpoint-1000`

对应训练命令（student generate，不加 `--generate_from_teacher`）：

```bash
source /mnt/bn/pistis/xinyu/hf/minionerec/.venv/bin/activate
export WANDB_MODE=disabled
unset WANDB_API_KEY
export DEBUG_REWARD=1

cd /opt/tiger/pistis_private/MiniOneRec
export CUDA_VISIBLE_DEVICES=0,1,2,3
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$(python - << 'PY'
import socket
s = socket.socket()
s.bind(('', 0))
print(s.getsockname()[1])
s.close()
PY
)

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
  --enable_reasoning \
  > sdft_student_gen.log 2>&1 &

echo $! > sdft_student_gen.pid
```

单卡离线评测（使用 MiniOneRec 的 `evaluate.py/calc.py`；物理 GPU=0）：

```bash
cd /opt/tiger/pistis_private/MiniOneRec
CATEGORY="Industrial_and_Scientific"
INFO_FILE=$(ls ./data/Amazon/info/${CATEGORY}*.txt | head -1)
TEST_FILE=$(ls ./data/Amazon/test/${CATEGORY}*11.csv | head -1)

MODEL="/mnt/bn/pistis/xinyu/hf/minionerec/sdft_ckpt_industrial_student/checkpoint-1000"
OUT_DIR="./results_2gpu/${CATEGORY}/sdft_student_ckpt1000"
mkdir -p "$OUT_DIR"

CUDA_VISIBLE_DEVICES=0 python -u ./evaluate.py \
  --base_model "$MODEL" \
  --info_file "$INFO_FILE" \
  --category "$CATEGORY" \
  --test_data_path "$TEST_FILE" \
  --result_json_data "$OUT_DIR/preds.json" \
  --batch_size 8 \
  --num_beams 50 \
  --max_new_tokens 256 \
  --length_penalty 0.0 \
  > "$OUT_DIR/evaluate.log" 2>&1

python ./calc.py \
  --path "$OUT_DIR/preds.json" \
  --item_path "$INFO_FILE" \
  > "$OUT_DIR/metrics.txt" 2>&1
```

评测结果（k = [1, 3, 5, 10, 20, 50]）：
- Student SDFT checkpoint-1000
  - NDCG: [0.06706375, 0.08335918, 0.08900806, 0.09753629, 0.10576885, 0.11641446]
  - HR:   [0.06706375, 0.09485992, 0.10853739, 0.13523053, 0.1681006, 0.22170748]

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

## 8) Teacher prompt 是否“有帮助”的定量验证（gold_sid logprob）

目标：在同一个模型下，只改变输入（`prompt` vs `teacher_prompt`），看 `gold_sid` 的条件对数概率是否提升。

### 8.1 方法

- 数据：`/mnt/bn/pistis/xinyu/hf/minionerec/sdft_data_industrial/train`
  - `prompt`: student messages（List[{role, content}]）
  - `teacher_prompt`: teacher messages（List[{role, content}]）
  - `gold_sid`: 目标SID字符串（例如 `"<a_223> <b_198> <c_173>"`）
- 指标：`gold_sid` 的**序列 logprob**（teacher vs student）
  - `delta_avg_logprob = teacher_avg_logprob - student_avg_logprob`
  - `delta_sum_logprob = teacher_sum_logprob - student_sum_logprob`

相比只看“单个SID token的softmax概率”，序列logprob有两个好处：
- 不要求 `"<a_123>"` 必须是词表中的单token（分词成多个token也能算）。
- 能覆盖 `"<a_*> <b_*> <c_*>"` 三段整体的一致性，而不是只看第一个token。

### 8.2 运行命令

```bash
cd /opt/tiger/pistis_private/MiniOneRec

python teacher_verify.py \
  --model_path /mnt/bn/pistis/xinyu/hf/minionerec/outputs/sft_industrial_qwen2.5-1.5b/final_checkpoint \
  --tokenizer_path /mnt/bn/pistis/xinyu/hf/minionerec/outputs/sft_industrial_qwen2.5-1.5b/final_checkpoint \
  --dataset_path /mnt/bn/pistis/xinyu/hf/minionerec/sdft_data_industrial/train \
  --max_examples 200 \
  --max_length 2048 \
  --output_csv teacher_verify_results.csv
```

输出：`/opt/tiger/pistis_private/MiniOneRec/teacher_verify_results.csv`

### 8.3 本次结果（200条样本）

终端汇总：
- `examples=200`
- `mean_delta_avg_logprob=1.084938`
- `pos_ratio=0.7700`

解读：
- `pos_ratio=0.77`：77% 的样本上，`teacher_prompt` 让 `gold_sid` 更“可能”（平均logprob变大）。
- `mean_delta_avg_logprob=1.0849`：平均每个 target token 的 logprob 提升约 +1.085。
  - 概率倍率近似为 `exp(1.085)≈2.96x`（按token平均口径）。
- 在本数据里 `token_count` 多为 5 左右，因此整段 `gold_sid` 的 logprob 和的提升期望约为 `5*1.085≈5.42`，对应整段概率倍率约 `exp(5.42)≈225x`（数量级理解用）。

从 `teacher_verify_results.csv` 前几十行也能看到：
- 大量样本 `delta_avg_logprob` 为正且幅度可观（例如 +2～+5）。
- 也存在一部分负例（teacher_prompt 反而降低 gold_sid 概率），需要单独排查其teacher内容是否引入歧义。

### 8.4 注意事项（非常重要）

- `teacher_prompt` 本身通常包含更强的信息（有时甚至包含 gold_sid 或非常接近的提示）。
  - 这类实验验证的是：在当前模型下，“把teacher信息写进prompt”是否会提升对正确SID的似然。
  - 但它不直接等价于：teacher reasoning 在“无标签泄漏”的生成 setting 下也一定有效。
- 建议做两个 sanity check：
  - 抽样检查 `teacher_prompt` 是否直接出现 `gold_sid`（或其子串）。
  - 取 `delta_avg_logprob` 最小/最大的样本，打印对应 `prompt/teacher_prompt/gold_sid` 做归因。

### 8.5 下一步（可选）

- 把 `delta_avg_logprob` 与训练日志里的 `rank/ndcg` 联动分析：
  - 看 logprob 提升是否真的转化为 top-k 命中与排序指标的提升。
- 统计更全面的分布：均值/中位数/分位数、`delta>0` 比例随不同item_id或不同历史长度的变化。