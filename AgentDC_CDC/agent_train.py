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

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from agent_utils import get_idx, statistics, cal_prototypes
from agent_loss import AgentLoss
from agent_qwen import QwenAgent
from agent_llava import LLaVAAgent
from exp.tools import tsne_plot
import pandas as pd

FLAGS = argparse.ArgumentParser(description='CDC Model')
FLAGS.add_argument('--config_env', help='Location of path config file')
FLAGS.add_argument('--config_exp', help='Location of experiments config file')
FLAGS.add_argument("--agent_model", type=str, default='./models/Qwen3-VL-8B-Instruct')
FLAGS.add_argument("--agent_backend", type=str, default='qwen', choices=['qwen', 'llava'])
FLAGS.add_argument("--qury_percentage", type=float, default=0.1)
FLAGS.add_argument("--sampling_strategy", type=str, default='entropy', choices=['entropy', 'random'])

def main():
    args = FLAGS.parse_args()
    p = parse_cfg(args.config_env, args.config_exp)
    p['agent_model'] = args.agent_model
    p['agent_backend'] = args.agent_backend
    p['qury_percentage'] = args.qury_percentage
    p['sampling_strategy'] = args.sampling_strategy

    # Data
    print('Get dataset and dataloaders')
    strong_transformations = get_strong_transformations(p)
    standard_transformations = get_standard_transformations(p)
    val_transformations = get_val_transformations(p)

    train_dataset = get_train_dataset(p, {'val': val_transformations,
                                            'standard': standard_transformations,
                                            'augment': strong_transformations},
                                        split=p['data']['split'], augmented = True)
    val_dataset = get_val_dataset(p, val_transformations)
    train_dataloader = get_train_dataloader(p, train_dataset)
    val_dataloader = get_val_dataloader(p, val_dataset)
    base_dataset = get_train_dataset(p, val_transformations, split=p['data']['split'])
    base_dataloader = get_val_dataloader(p, base_dataset)
    print('Strong transforms:', strong_transformations)
    print('Standard transforms:', standard_transformations)
    print('Validation transforms:', val_transformations)
    print('Train samples %d - Val samples %d' %(len(train_dataset), len(val_dataset)))

    # Model
    print('Get model')
    model = get_model(p)

    # Get criterion
    criterion = AgentLoss(True)
    criterion.cuda()
    print(criterion)

    # Optimizer
    optimizer = get_optimizer(p, model)
    print(optimizer)

    # Checkpoint
    if os.path.exists(p['cdc_best_model']):
        print('Restart from checkpoint {}'.format(p['cdc_best_model']))
        checkpoint = torch.load(p['cdc_best_model'], map_location='cpu')
        model.load_state_dict(checkpoint['model'], strict=False)
    else:
        print('No checkpoint file at {}'.format(p['cdc_best_model']))
    start_epoch = 0
    model = torch.nn.DataParallel(model)
    model = model.cuda()

    # # Evaluate
    # predictions, features = get_predictions(p, val_dataloader, model, return_features=True)
    # clustering_stats = hungarian_evaluate(p, p['cdc_dir'], start_epoch, 0,
    #                                       predictions, title=p['cluster_eval']['plot_title'],
    #                                       compute_confusion_matrix=False)
    # print(clustering_stats)

    # Step 1: get anchors & query_samples
    predictions, features_bef = get_predictions(p, base_dataloader, model, True)
    mask_all, query_pre, query_target, anchor_idx = get_idx(predictions[0], features_bef, base_dataset, train_dataset, p, True, strategy=p['sampling_strategy'])
    query_idx = torch.where(mask_all)[0]
    tsne_plot(features_bef, predictions[0]['targets'], anchor_idx, query_idx, p['agent_dir']+f"/{p['data']['dataset']}_agent_bef.svg")
    print(f"The total number of samples is: {len(mask_all)}.\nThe number of query samples is: {len(query_idx)}.")

    # # Step 2: pseudo_label from AgentDC
    query_acc = {'query_bef': 0, 'query_aft':0}
    if p['sampling_strategy'] == 'random':
        # Reuse cached pseudo-labels from max-ratio run; only call VLM when cache is missing.
        pseudo_cache = os.path.join(p['agent_dir'], 'random_pseudo_labels_max.npy')
        caption_path = os.path.join(p['agent_dir'], 'anchor_caption.txt')
        if os.path.exists(pseudo_cache):
            k = len(query_idx)
            pseudo_labels = torch.from_numpy(np.load(pseudo_cache))[:k]
            print(f'[random] Loaded pseudo-labels from cache, using first {k}.')
        else:
            agent = LLaVAAgent(model_path=p['agent_model']) if p['agent_backend'] == 'llava' else QwenAgent(model_path=p['agent_model'])
            if os.path.exists(caption_path):
                with open(caption_path, 'r', encoding='utf-8') as f:
                    anchor_captions = [l.strip() for l in f if l.strip()]
            else:
                anchor_captions = agent.caption_image(base_dataset, anchor_idx, p['agent_dir'])
            pseudo_labels = agent.match_query_to_anchors(base_dataset, query_idx, anchor_captions,
                                                         allow_negative=False)
            agent.release()
            np.save(pseudo_cache, pseudo_labels.cpu().numpy())
            print(f'[random] Saved {len(query_idx)} pseudo-labels to cache.')
    else:
        agent = LLaVAAgent(model_path=p['agent_model']) if p['agent_backend'] == 'llava' else QwenAgent(model_path=p['agent_model'])
        anchor_captions = agent.caption_image(base_dataset, anchor_idx, None)
        pseudo_labels = agent.match_query_to_anchors(base_dataset, query_idx, anchor_captions)
        agent.release()

    # groud truth or pseudo label
    targets = torch.tensor(train_dataset.dataset.targets)
    targets[mask_all] = pseudo_labels
    train_dataset.dataset.targets = targets.tolist()
    mask_all, query_acc = statistics(mask_all, query_target, query_pre, pseudo_labels)

    # Step3: fine-tuning DC model
    best_nmi = 0
    print('Starting main loop', 'blue')
    for epoch in range(start_epoch, p['max_epochs']):
        print('Epoch %d/%d' % (epoch + 1, p['max_epochs']))

        # Train
        print('Train ...')
        agent_train(train_dataloader, model, criterion, optimizer, epoch, mask_all)

        print('Make prediction on validation set ...')
        predictions = get_predictions(p, val_dataloader, model)
        clustering_stats = hungarian_evaluate(p, p['cdc_dir'], epoch, 0, predictions,
                                              title=p['cluster_eval']['plot_title'],
                                              compute_confusion_matrix=False)
        print('CDC-Clu ', clustering_stats)
        if clustering_stats['NMI'] > best_nmi:
            best_nmi = clustering_stats['NMI']
            best_stats = clustering_stats

        # if epoch + 1 == p['max_epochs']:
        #     predictions, features_aft = get_predictions(p, base_dataloader, model, return_features=True)
            # tsne_plot(features_aft, predictions[0]['targets'], anchor_idx, query_idx, p['agent_dir']+f"/{p['data']['dataset']}_agent_bef.pdf")

    if p['sampling_strategy'] == 'random':
        result_file = 'results_random.csv'
    elif p['agent_backend'] == 'llava':
        result_file = 'results_llava.csv'
    else:
        result_file = 'results.csv'
    selected_metrics = {'qury_percentage': p['qury_percentage']} | \
                       {k: best_stats[k] for k in ['NMI', 'ACC', 'ARI']} | query_acc
    result_path = os.path.join(p['agent_dir'], result_file)
    file_exists = os.path.isfile(result_path)
    df = pd.DataFrame([selected_metrics])
    df.to_csv(result_path, mode='a', index=False, header=not file_exists)
    print(f"Stats saved to {result_path}")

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