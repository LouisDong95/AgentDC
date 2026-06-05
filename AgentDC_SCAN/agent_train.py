import argparse
import copy
import os
import torch
import sys
import numpy as np
from utils.config import create_config
from utils.common_config import get_train_dataset, get_train_transformations,\
                                get_val_dataset, get_val_transformations,\
                                get_train_dataloader, get_val_dataloader,\
                                get_optimizer, get_model, adjust_learning_rate,\
                                get_criterion
from utils.ema import EMA
from utils.evaluate_utils import get_predictions, hungarian_evaluate, kmeans
from utils.train_utils import agent_train
from termcolor import colored

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from agent_utils import get_idx, statistics, cal_prototypes
from agent_loss import AgentLoss
from agent_qwen import QwenAgent, QwenVLEmbedding
from agent_llava import LLaVAAgent
from exp.tools import tsne_plot
import pandas as pd

# Parser
parser = argparse.ArgumentParser(description='Self-labeling')
parser.add_argument('--config_env',
                    help='Config file for the environment')
parser.add_argument('--config_exp',
                    help='Config file for the experiment')
parser.add_argument("--agent_model", type=str, default='./models/Qwen3-VL-8B-Instruct')
parser.add_argument("--agent_backend", type=str, default='qwen', choices=['qwen', 'llava'])
parser.add_argument("--qury_percentage", type=float, default=0.1)
parser.add_argument("--sampling_strategy", type=str, default='entropy', choices=['entropy', 'random'])
args = parser.parse_args()

def main():
    # Retrieve config file
    p = create_config(args.config_env, args.config_exp)
    print(colored(p, 'red'))
    p['agent_model'] = args.agent_model
    p['agent_backend'] = args.agent_backend
    p['qury_percentage'] = args.qury_percentage
    p['sampling_strategy'] = args.sampling_strategy

    # Transforms
    strong_transforms = get_train_transformations(p)
    val_transforms = get_val_transformations(p)
    train_dataset = get_train_dataset(p, {'standard': val_transforms, 'augment': strong_transforms},
                                        split='train', to_augmented_dataset=True)
    train_dataloader = get_train_dataloader(p, train_dataset)
    val_dataset = get_val_dataset(p, val_transforms)
    val_dataloader = get_val_dataloader(p, val_dataset)
    print(colored('Train samples %d - Val samples %d' %(len(train_dataset), len(val_dataset)), 'yellow'))
    base_dataset = get_train_dataset(p, val_transforms, split='train')
    base_dataloader = get_val_dataloader(p, base_dataset)
    print('Train transforms:', strong_transforms)
    print('Validation transforms:', val_transforms)
    print('Train samples %d - Val samples %d' % (len(train_dataset), len(val_dataset)))

    # Get model
    print(colored('Retrieve model', 'blue'))
    model = get_model(p, p['scan_model'])
    print(model)
    model = torch.nn.DataParallel(model)
    model = model.cuda()

    # EMA
    if p['use_ema']:
        ema = EMA(model, alpha=p['ema_alpha'])
    else:
        ema = None

    # Get criterion
    print(colored('Get loss', 'blue'))
    criterion = AgentLoss(True)
    criterion.cuda()
    print(criterion)

    # CUDNN
    print(colored('Set CuDNN benchmark', 'blue'))
    torch.backends.cudnn.benchmark = True

    # Optimizer
    print(colored('Retrieve optimizer', 'blue'))
    optimizer = get_optimizer(p, model)
    print(optimizer)

    # # val bef agent train
    # predictions = get_predictions(p, val_dataloader, model, return_features=False)
    # clustering_stats = hungarian_evaluate(0, predictions, compute_confusion_matrix=False)
    # print(f"Val bef agent train:{clustering_stats}")

    # # VL-Embedding
    # agent = QwenVLEmbedding()
    # embedding, targets = agent.embedding(val_dataloader, val_dataset)
    # clustering_stats = kmeans(embedding, targets, p['num_classes'])
    # print(f"Val bef agent train:{clustering_stats}")

    # Step 1: get anchors & query_samples
    predictions, features_bef = get_predictions(p, base_dataloader, model, True)
    mask_all, query_pre, query_target, anchor_idx = get_idx(predictions[0], features_bef, base_dataset, train_dataset, p, True, strategy=p['sampling_strategy'])
    query_idx = torch.where(mask_all)[0]
    # tsne_plot(features_bef, predictions[0]['targets'], anchor_idx, query_idx, p['agent_dir']+f"/{p['data']['dataset']}_agent_bef.pdf")
    print(f"The total number of samples is: {len(mask_all)}.\nThe number of query samples is: {len(query_idx)}.")

    # # Step 2: pseudo_label from AgentDC
    query_acc = {'query_bef': 0, 'query_aft':0}
    if p['sampling_strategy'] == 'random':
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
    # ImageNetSubset stores labels in self.imgs tuples; other datasets use .targets list
    if hasattr(train_dataset.dataset, 'imgs') and not hasattr(train_dataset.dataset, 'targets'):
        imgs = list(train_dataset.dataset.imgs)
        for rel_i, abs_i in enumerate(torch.where(mask_all)[0].tolist()):
            path, _ = imgs[abs_i]
            imgs[abs_i] = (path, int(pseudo_labels[rel_i]))
        train_dataset.dataset.imgs = imgs
    else:
        targets = torch.tensor(train_dataset.dataset.targets)
        targets[mask_all] = pseudo_labels
        train_dataset.dataset.targets = targets.tolist()
    mask_all, query_acc = statistics(mask_all, query_target, query_pre, pseudo_labels)

    # Step3: fine-tuning DC model
    best_nmi = 0
    print(colored('Starting main loop', 'blue'))
    for epoch in range(0, p['epochs']):
        print(colored('Epoch %d/%d' % (epoch + 1, p['epochs']), 'yellow'))
        print(colored('-' * 10, 'yellow'))

        # Adjust lr
        lr = adjust_learning_rate(p, optimizer, epoch)
        print('Adjusted learning rate to {:.5f}'.format(lr))

        # Perform self-labeling
        print('Train ...')
        agent_train(train_dataloader, model, criterion, optimizer, epoch, mask_all, ema=ema)

        # Evaluate (To monitor progress - Not for validation)
        print('Evaluate ...')
        predictions = get_predictions(p, val_dataloader, model, return_features=False)
        clustering_stats = hungarian_evaluate(0, predictions, compute_confusion_matrix=False)
        print(clustering_stats)
        if clustering_stats['NMI'] > best_nmi:
            best_nmi = clustering_stats['NMI']
            best_stats = clustering_stats

        # if epoch + 1 == p['epochs']:
        #     predictions, features_aft = get_predictions(p, base_dataloader, model, return_features=True)
            # tsne_plot(features_aft, predictions[0]['targets'], anchor_idx, query_idx, p['agent_dir']+f"/{p['data']['dataset']}_agent_bef.pdf")

    if p['sampling_strategy'] == 'random':
        result_file = 'results_random.csv'
    elif p['agent_backend'] == 'llava':
        result_file = 'results_llava.csv'
    else:
        result_file = 'results.csv'
    selected_metrics = {'qury_percentage': args.qury_percentage} | \
                       {k: best_stats[k] for k in ['NMI', 'ACC', 'ARI']} | query_acc
    result_path = os.path.join(p['agent_dir'], result_file)
    file_exists = os.path.isfile(result_path)
    df = pd.DataFrame([selected_metrics])
    df.to_csv(result_path, mode='a', index=False, header=not file_exists)
    print(f"Stats saved to {result_path}")

if __name__ == "__main__":
    main()