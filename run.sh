#!/usr/bin/env bash
# Reference script — individual commands for each experiment.
# For bulk runs use the dedicated scripts: run_llava.sh, run_zeroshot.sh

# ── AgentDC_SCAN (Qwen) ───────────────────────────────────────────────────────
python AgentDC_SCAN/agent_train.py --config_env AgentDC_SCAN/configs/env.yml --config_exp AgentDC_SCAN/configs/agent/agent_cifar10.yml --qury_percentage 0.1
python AgentDC_SCAN/agent_train.py --config_env AgentDC_SCAN/configs/env.yml --config_exp AgentDC_SCAN/configs/agent/agent_cifar20.yml
python AgentDC_SCAN/agent_train.py --config_env AgentDC_SCAN/configs/env.yml --config_exp AgentDC_SCAN/configs/agent/agent_stl10.yml
python AgentDC_SCAN/agent_train.py --config_env AgentDC_SCAN/configs/env.yml --config_exp AgentDC_SCAN/configs/agent/agent_imagenet10.yml
python AgentDC_SCAN/agent_train.py --config_env AgentDC_SCAN/configs/env.yml --config_exp AgentDC_SCAN/configs/agent/agent_imagenetdogs.yml

# ── AgentDC_CDC (Qwen) ────────────────────────────────────────────────────────
python AgentDC_CDC/agent_train.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_cifar10.yaml --qury_percentage 0.1
python AgentDC_CDC/agent_train.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_cifar20.yaml
python AgentDC_CDC/agent_train.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_stl10.yaml
python AgentDC_CDC/agent_train.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_imagenet10.yaml
python AgentDC_CDC/agent_train.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_imagenetdogs.yaml

# ── AgentDC_SCAN / CDC (LLaVA)  →  bash run_llava.sh ─────────────────────────

# ── Zero-shot via VL-embedding (5 datasets)  →  bash run_zeroshot.sh ──────────
python AgentDC_CDC/zeroshot_eval.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_cifar10.yaml    --embed_model ./models/Qwen3-VL-Embedding-8B --batch_size 16
python AgentDC_CDC/zeroshot_eval.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_cifar20.yaml    --embed_model ./models/Qwen3-VL-Embedding-8B --batch_size 16
python AgentDC_CDC/zeroshot_eval.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_stl10.yaml      --embed_model ./models/Qwen3-VL-Embedding-8B --batch_size 16
python AgentDC_CDC/zeroshot_eval.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_imagenetdogs.yaml --embed_model ./models/Qwen3-VL-Embedding-8B --batch_size 4
python AgentDC_CDC/zeroshot_eval.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_imagenet10.yaml  --embed_model ./models/Qwen3-VL-Embedding-8B --batch_size 1
