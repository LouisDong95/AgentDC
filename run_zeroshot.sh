#!/usr/bin/env bash
# Zero-shot classification using class-name lists + Qwen on 5 datasets

EMBED_MODEL="./models/Qwen3-VL-Embedding-8B"
ENV_CFG="AgentDC_CDC/scripts/cdc/env.yaml"

# small datasets (32×32): batch_size=16
for DATASET in cifar10 cifar20 stl10; do
    python AgentDC_CDC/zeroshot_eval.py \
        --config_env  $ENV_CFG \
        --config_exp  AgentDC_CDC/scripts/agent/agent_${DATASET}.yaml \
        --embed_model $EMBED_MODEL \
        --batch_size  16
done

# imagenetdogs (224×224): batch_size=4
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python AgentDC_CDC/zeroshot_eval.py \
    --config_env  $ENV_CFG \
    --config_exp  AgentDC_CDC/scripts/agent/agent_imagenetdogs.yaml \
    --embed_model $EMBED_MODEL \
    --batch_size  4

# imagenet10 (224×224, only 500 imgs): batch_size=1 to stay within VRAM
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python AgentDC_CDC/zeroshot_eval.py \
    --config_env  $ENV_CFG \
    --config_exp  AgentDC_CDC/scripts/agent/agent_imagenet10.yaml \
    --embed_model $EMBED_MODEL \
    --batch_size  1
