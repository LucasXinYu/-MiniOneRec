#!/bin/bash
# SFT script configured for 4 GPUs (3,4,5,6) with Qwen2.5-1.5B-Instruct

export NCCL_IB_DISABLE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-3,4,5,6}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}"
OUTPUT_DIR="${OUTPUT_DIR:-/mnt/bn/pistis/xinyu/hf/minionerec/outputs/sft_industrial_qwen2.5-1.5b}"
 



for category in "Industrial_and_Scientific"; do
    train_file=$(ls -f ./data/Amazon/train/${category}*11.csv)
    eval_file=$(ls -f ./data/Amazon/valid/${category}*11.csv)
    test_file=$(ls -f ./data/Amazon/test/${category}*11.csv)
    info_file=$(ls -f ./data/Amazon/info/${category}*.txt)
    echo "Train: ${train_file}"
    echo "Eval:  ${eval_file}"
    echo "Info:  ${info_file}"

    torchrun --nproc_per_node 4 \
            --master_addr "${MASTER_ADDR}" \
            --master_port "${MASTER_PORT}" \
            sft.py \
            --base_model ${BASE_MODEL} \
            --batch_size 128 \
            --micro_batch_size 4 \
            --train_file ${train_file} \
            --eval_file ${eval_file} \
            --output_dir ${OUTPUT_DIR} \
            --wandb_project minionerec_repro \
            --wandb_run_name sft_industrial \
            --category ${category} \
            --train_from_scratch False \
            --seed 42 \
            --sid_index_path ./data/Amazon/index/Industrial_and_Scientific.index.json \
            --item_meta_path ./data/Amazon/index/Industrial_and_Scientific.item.json \
            --freeze_LLM False
done
