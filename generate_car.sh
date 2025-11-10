#!/bin/bash

# run_pipeline_simple.sh
# 简洁版本：直接运行两个数据集

# 设置变量
SCRIPT_DIR="/root/autodl-tmp/gemma_sd"
TRAIN_SCRIPT="/root/autodl-tmp/gemma_sd/train_CUB.py"

# 创建日志目录
mkdir -p logs
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="logs/pipeline_${TIMESTAMP}.log"

echo "=== 开始car数据集训练流程 ===" | tee -a "${LOG_FILE}"
echo "开始时间: $(date)" | tee -a "${LOG_FILE}"
echo "日志文件: ${LOG_FILE}" | tee -a "${LOG_FILE}"

# 步骤1: 生成 car 数据集合成图像
echo "步骤1: 生成 car 数据集合成图像..." | tee -a "${LOG_FILE}"
python ${SCRIPT_DIR}/generate_aircraft.py \
    --cdp "/root/autodl-tmp/dataset/StandfordCar/cdp" \
    --cip_pad "/root/autodl-tmp/dataset/StandfordCar/cip_pad" \
    --desc_json "/root/autodl-tmp/dataset/CUB/bird_ecology_priors.json" \
    --gen_background_text "/root/autodl-tmp/dataset/StandfordCar/gen_background_text" \
    --output "result_car" \
    --sd_model "/root/autodl-tmp/AI-ModelScope/stable-diffusion-3___5-large" \
    --gemma "/home/wangshouli/cache/hub/models/LLM-Research/gemma-3-4b-it" \
    --per_img 1 \
    --size 448 \
    --sd_device "cuda:0" \
    --gemma_device "cuda:1" \
    --prompt_db_ratio 0.5 \
    --described_bg_ratio 0.5 \
    --dataset_type "car" 

if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo "✅ car 生成完成" | tee -a "${LOG_FILE}"
else
    echo "❌ car 生成失败，退出流程" | tee -a "${LOG_FILE}"
    exit 1
fi


# 步骤2: 训练 car 模型
echo "步骤4: 训练 car 模型..." | tee -a "${LOG_FILE}"
python ${TRAIN_SCRIPT} \
    --dataset "car" \
    --gpu 0 \
    --model "resnet18" \
    --lr 0.01 \
    --syn_multiplier 1 \
    --size 448 \
    --batch_size 32 \
    --dataset_root "/root/autodl-tmp/dataset/origin" \
    --syn_root "result_car/images" \
    --amp \
    --early_stop \
    --patience 10 2>&1 | tee -a "${LOG_FILE}"

if [ ${PIPESTATUS[0]} -eq 0 ]; then
    echo "✅ car 训练完成" | tee -a "${LOG_FILE}"
else
    echo "❌ car 训练失败" | tee -a "${LOG_FILE}"
fi

echo "=== 完整流程结束 ===" | tee -a "${LOG_FILE}"
echo "结束时间: $(date)" | tee -a "${LOG_FILE}"
echo "所有任务完成！" | tee -a "${LOG_FILE}"