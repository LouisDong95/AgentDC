#!/usr/bin/env bash
# LLaVA-OneVision experiments on CIFAR-10 and ImageNet-Dogs
# Results saved to results_llava.csv in each dataset's agent/ directory.

source /opt/anaconda/etc/profile.d/conda.sh
conda activate torch2.0

LLAVA_MODEL="./models/llava-onevision-qwen2-7b-ov-chat-hf"
BACKEND="llava"

# ── AgentDC_SCAN · CIFAR-10 ──────────────────────────────────────────────────
for RATIO in 0.01 0.02 0.05 0.1 0.2; do
    python AgentDC_SCAN/agent_train.py \
        --config_env AgentDC_SCAN/configs/env.yml \
        --config_exp AgentDC_SCAN/configs/agent/agent_cifar10.yml \
        --agent_backend $BACKEND \
        --agent_model $LLAVA_MODEL \
        --qury_percentage $RATIO
done

# ── AgentDC_SCAN · ImageNet-Dogs ─────────────────────────────────────────────
for RATIO in 0.05 0.1 0.2 0.3 0.4; do
    python AgentDC_SCAN/agent_train.py \
        --config_env AgentDC_SCAN/configs/env.yml \
        --config_exp AgentDC_SCAN/configs/agent/agent_imagenetdogs.yml \
        --agent_backend $BACKEND \
        --agent_model $LLAVA_MODEL \
        --qury_percentage $RATIO
done

# ── AgentDC_CDC · CIFAR-10 ───────────────────────────────────────────────────
for RATIO in 0.01 0.02 0.05 0.1 0.2; do
    python AgentDC_CDC/agent_train.py \
        --config_env AgentDC_CDC/scripts/cdc/env.yaml \
        --config_exp AgentDC_CDC/scripts/agent/agent_cifar10.yaml \
        --agent_backend $BACKEND \
        --agent_model $LLAVA_MODEL \
        --qury_percentage $RATIO
done

# ── AgentDC_CDC · ImageNet-Dogs ──────────────────────────────────────────────
for RATIO in 0.05 0.1 0.2 0.3 0.4; do
    python AgentDC_CDC/agent_train.py \
        --config_env AgentDC_CDC/scripts/cdc/env.yaml \
        --config_exp AgentDC_CDC/scripts/agent/agent_imagenetdogs.yaml \
        --agent_backend $BACKEND \
        --agent_model $LLAVA_MODEL \
        --qury_percentage $RATIO
done
