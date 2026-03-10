import logging
import re
import warnings

logging.captureWarnings(True)
warnings.filterwarnings('always', category=DeprecationWarning,
                        module=r'^{0}.'.format(re.escape(__name__)))
warnings.warn("This is a DeprecationWarning",category=DeprecationWarning)

import argparse
import os
import sys
import torch
import random
import numpy as np

from cdc.args import parse_cfg, get_model, get_strong_transformations,\
    get_val_transformations, get_standard_transformations,\
    get_train_dataloader, get_val_dataloader,\
    get_train_dataset,get_val_dataset, get_optimizer
from cdc.utils.evaluate_utils import get_predictions, \
    hungarian_evaluate
from cdc.methods.calibrate_train import agent_train
from cdc.backbones.models import CaliMLP

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from agent_utils import get_idx, statistics, cal_prototypes
from agent_loss import AgentLoss
from agent_qwen import QwenAgent

FLAGS = argparse.ArgumentParser(description='CDC Model')
FLAGS.add_argument('--config_env', help='Location of path config file')
FLAGS.add_argument('--config_exp', help='Location of experiments config file')
FLAGS.add_argument("--qury_percentage", type=float, default=0.2)

def main():
    args = FLAGS.parse_args()
    cfg = parse_cfg(args.config_env, args.config_exp)
    cfg['qury_percentage'] = args.qury_percentage

    # Data
    print('Get dataset and dataloaders')
    strong_transformations = get_strong_transformations(cfg)
    standard_transformations = get_standard_transformations(cfg)
    val_transformations = get_val_transformations(cfg)

    train_dataset = get_train_dataset(cfg, {'val': val_transformations,
                                            'standard': standard_transformations,
                                            'augment': strong_transformations},
                                        split=cfg['data']['split'], augmented = True)
    val_dataset = get_val_dataset(cfg, val_transformations)
    train_dataloader = get_train_dataloader(cfg, train_dataset)
    val_dataloader = get_val_dataloader(cfg, val_dataset)
    base_dataset = get_train_dataset(cfg, val_transformations, split=cfg['data']['split'])
    base_dataloader = get_val_dataloader(cfg, base_dataset)
    print('Strong transforms:', strong_transformations)
    print('Standard transforms:', standard_transformations)
    print('Validation transforms:', val_transformations)
    print('Train samples %d - Val samples %d' %(len(train_dataset), len(val_dataset)))

    # Model
    print('Get model')
    model = get_model(cfg)

    cali_mlp = CaliMLP(cfg)
    cali_mlp = cali_mlp.cuda()

    # Get criterion
    criterion = AgentLoss(True)
    criterion.cuda()
    print(criterion)

    # Optimizer
    optimizer = get_optimizer(cfg, model)
    print(optimizer)

    # # Checkpoint
    # if os.path.exists(cfg['cdc_best_model']):
    #     print('Restart from checkpoint {}'.format(cfg['cdc_best_model']))
    #     checkpoint = torch.load(cfg['cdc_best_model'], map_location='cpu')
    #     model.load_state_dict(checkpoint['model'], strict=False)
    #     cali_mlp.load_state_dict(checkpoint['cali_mlp'])
    # else:
    #     print('No checkpoint file at {}'.format(cfg['cdc_best_model']))
    start_epoch = 0

    # Evaluate
    predictions, features = get_predictions(cfg, val_dataloader, model, return_features=True)
    clustering_stats = hungarian_evaluate(cfg, cfg['cdc_dir'], start_epoch, 0,
                                          predictions, title=cfg['cluster_eval']['plot_title'],
                                          compute_confusion_matrix=False)
    print(clustering_stats)


    # Step 1: get anchors & query_samples
    predictions, features = get_predictions(cfg, base_dataloader, model, True)
    query_matrix, query_pre, query_target, anchor_idx = get_idx(predictions[0], features, base_dataset, train_dataset, cfg, True)
    query_idx = torch.where(query_matrix)[0].tolist()
    print(f"The total number of samples is: {len(query_matrix)}.\nThe number of query samples is: {len(query_idx)}.")

    # Agent Deep Clustering
    agent = QwenAgent()
    caption_path = os.path.join(cfg['agent_dir'], 'anchor_caption.txt')
    if os.path.exists(caption_path):
        with open(caption_path, "r", encoding="utf-8") as f:
            anchor_captions = [line.strip() for line in f if line.strip()]
        print("Anchor_captions already exists！！！")
    else:
        anchor_captions = agent.caption_image(base_dataset, anchor_idx, cfg['agent_dir'])
        print("Anchor_captions generated successfully！！！")

    # pseudo_labels = agent.match_query_to_anchors(base_dataset, query_idx, anchor_captions)
    # targets = torch.tensor(train_dataset.dataset.targets)
    # targets[query_matrix] = pseudo_labels
    # train_dataset.dataset.targets = targets.tolist()
    # query_matrix = statistics(query_matrix, query_target, query_pre, pseudo_labels)


    # Main loop
    print('Starting main loop', 'blue')
    for epoch in range(start_epoch, cfg['max_epochs']):
        print('Epoch %d/%d' % (epoch + 1, cfg['max_epochs']))
        # Train
        print('Train ...')

        prototypes = cal_prototypes(model, train_dataset, anchor_idx)
        prototypes = prototypes.cuda()

        agent_train(train_dataloader, model, criterion, optimizer, epoch, query_matrix, prototypes)

        print('Make prediction on validation set ...')
        predictions = get_predictions(cfg, val_dataloader, model)
        clustering_stats = hungarian_evaluate(cfg, cfg['cdc_dir'], epoch, 0, predictions,
                                              title=cfg['cluster_eval']['plot_title'],
                                              compute_confusion_matrix=False)
        print('CDC-Clu ', clustering_stats)
        # predictions = get_predictions(cfg, val_dataloader, model, cali_mlp = cali_mlp)
        # clustering_stats = calibration_evaluate(cfg, cfg['cdc_dir'], epoch, 0, predictions,
        #                                       title=cfg['cluster_eval']['plot_title'],
        #                                       compute_confusion_matrix=False)
        # print('CDC-Cal ', clustering_stats)


if __name__ == "__main__":
    seed = 1024
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(True)
    main()