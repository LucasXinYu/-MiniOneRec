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