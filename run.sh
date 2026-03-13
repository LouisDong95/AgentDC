# run AgentDC_SCAN
python AgentDC_SCAN/agent_train.py --config_env AgentDC_SCAN/configs/env.yml --config_exp AgentDC_SCAN/configs/agent/agent_cifar10.yml --qury_percentage 0.1
python AgentDC_SCAN/agent_train.py --config_env AgentDC_SCAN/configs/env.yml --config_exp AgentDC_SCAN/configs/agent/agent_cifar20.yml
python AgentDC_SCAN/agent_train.py --config_env AgentDC_SCAN/configs/env.yml --config_exp AgentDC_SCAN/configs/agent/agent_stl10.yml
python AgentDC_SCAN/agent_train.py --config_env AgentDC_SCAN/configs/env.yml --config_exp AgentDC_SCAN/configs/agent/agent_imagenet10.yml
python AgentDC_SCAN/agent_train.py --config_env AgentDC_SCAN/configs/env.yml --config_exp AgentDC_SCAN/configs/agent/agent_imagenetdogs.yml

# run AgentDC_CDC
python AgentDC_CDC/agent_train.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_cifar10.yaml --qury_percentage 0.1
python AgentDC_CDC/agent_train.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_cifar20.yaml
python AgentDC_CDC/agent_train.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_stl10.yaml
python AgentDC_CDC/agent_train.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_imagenet10.yaml
python AgentDC_CDC/agent_train.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_imagenetdogs.yaml
python AgentDC_CDC/agent_train.py --config_env AgentDC_CDC/scripts/cdc/env.yaml --config_exp AgentDC_CDC/scripts/agent/agent_tinyimagenet.yaml