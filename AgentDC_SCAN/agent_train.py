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
from exp.tools import tsne_plot

# Parser
parser = argparse.ArgumentParser(description='Self-labeling')
parser.add_argument('--config_env',
                    help='Config file for the environment')
parser.add_argument('--config_exp',
                    help='Config file for the experiment')
parser.add_argument("--qury_percentage", type=float, default=0.1)
args = parser.parse_args()

def main():
    # Retrieve config file
    p = create_config(args.config_env, args.config_exp)
    print(colored(p, 'red'))
    p['qury_percentage'] = args.qury_percentage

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

    # val bef agent train
    predictions, features_bef = get_predictions(p, val_dataloader, model, return_features=True)
    clustering_stats = hungarian_evaluate(0, predictions, compute_confusion_matrix=False)
    print(f"Val bef agent train:{clustering_stats}")
    # tsne_plot(features_bef, predictions[0]['targets'], p['agent_dir']+'/agent_bef')

    # # VL-Embedding
    # agent = QwenVLEmbedding()
    # embedding, targets = agent.embedding(val_dataloader, val_dataset)
    # clustering_stats = kmeans(embedding, targets, p['num_classes'])
    # print(f"Val bef agent train:{clustering_stats}")

    # Step 1: get anchors & query_samples
    predictions, features = get_predictions(p, base_dataloader, model, True)
    query_matrix, query_pre, query_target, anchor_idx = get_idx(predictions[0], features, base_dataset, train_dataset, p, False)
    query_idx = torch.where(query_matrix)[0].tolist()
    print(f"The total number of samples is: {len(query_matrix)}.\nThe number of query samples is: {len(query_idx)}.")

    # Step 2: pseudo_label from AgentDC
    qury_path = os.path.join(p['agent_dir'], f"pseudo_labels_{p['qury_percentage']}.npy")
    if os.path.exists(qury_path):
        pseudo_labels = torch.from_numpy(np.load(qury_path))
    else:
        agent = QwenAgent()
        caption_path = os.path.join(p['agent_dir'], 'anchor_caption.txt')
        if os.path.exists(caption_path):
            with open(caption_path, "r", encoding="utf-8") as f:
                anchor_captions = [line.strip() for line in f if line.strip()]
            print("Anchor_captions already exists！！！")
        else:
            anchor_captions = agent.caption_image(base_dataset, anchor_idx, p['agent_dir'])
        pseudo_labels = agent.match_query_to_anchors(base_dataset, query_idx, anchor_captions)
        np.save(qury_path, pseudo_labels.cpu().numpy())
        agent.release()

    # groud truth or pseudo label
    targets = torch.tensor(train_dataset.dataset.targets)
    targets[query_matrix] = pseudo_labels
    train_dataset.dataset.targets = targets.tolist()
    query_matrix = statistics(query_matrix, query_target, query_pre, pseudo_labels)

    # Step3: fine-tuning DC model
    print(colored('Starting main loop', 'blue'))
    for epoch in range(0, p['epochs']):
        print(colored('Epoch %d/%d' % (epoch + 1, p['epochs']), 'yellow'))
        print(colored('-' * 10, 'yellow'))

        # Adjust lr
        lr = adjust_learning_rate(p, optimizer, epoch)
        print('Adjusted learning rate to {:.5f}'.format(lr))

        # Perform self-labeling
        print('Train ...')

        # prototypes = cal_prototypes(model, train_dataset, anchor_idx)

        agent_train(train_dataloader, model, criterion, optimizer, epoch, query_matrix, prototypes=None, ema=ema)

        # Evaluate (To monitor progress - Not for validation)
        print('Evaluate ...')
        predictions, features_aft = get_predictions(p, val_dataloader, model, return_features=True)
        clustering_stats = hungarian_evaluate(0, predictions, compute_confusion_matrix=False)
        print(clustering_stats)

        # if epoch + 1 == p['epochs']:
        #     tsne_plot(features_aft, predictions[0]['targets'], p['agent_dir']+'/agent_aft')

        # # Checkpoint
        # print('Checkpoint ...')
        # torch.save({'optimizer': optimizer.state_dict(), 'model': model.state_dict(),
        #             'epoch': epoch + 1}, p['selflabel_checkpoint'])
        # torch.save(model.module.state_dict(), p['selflabel_model'])



if __name__ == "__main__":
    main()