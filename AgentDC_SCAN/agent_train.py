import argparse
import os
import torch
import sys

from utils.config import create_config
from utils.common_config import get_train_dataset, get_train_transformations,\
                                get_val_dataset, get_val_transformations,\
                                get_train_dataloader, get_val_dataloader,\
                                get_optimizer, get_model, adjust_learning_rate,\
                                get_criterion
from utils.evaluate_utils import get_predictions, hungarian_evaluate
from utils.train_utils import agent_train
from termcolor import colored

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from agent_utils import get_idx, statistics, cal_prototypes
from agent_loss import AgentLoss
from agent_qwen import QwenAgent

# Parser
parser = argparse.ArgumentParser(description='Self-labeling')
parser.add_argument('--config_env',
                    help='Config file for the environment')
parser.add_argument('--config_exp',
                    help='Config file for the experiment')
parser.add_argument("--qury_percentage", type=float, default=0.2)
args = parser.parse_args()

def main():
    # Retrieve config file
    p = create_config(args.config_env, args.config_exp)
    print(colored(p, 'red'))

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
    model = model.cuda()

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
    # predictions = get_predictions(p, val_dataloader, model)
    # clustering_stats = hungarian_evaluate(0, predictions, compute_confusion_matrix=False)
    # print(f"Val bef agent train:{clustering_stats}")

    # Step 1: get anchors & query_samples
    predictions, features = get_predictions(p, base_dataloader, model, True)
    query_matrix, query_pre, query_target, anchor_idx = get_idx(predictions[0], features, train_dataset, args.qury_percentage)
    query_idx = torch.where(query_matrix)[0].tolist()
    print(f"The total number of samples is: {len(query_matrix)}.\nThe number of query samples is: {len(query_idx)}.")

    # Agent Deep Clustering
    agent = QwenAgent()
    caption_path = os.path.join(p['agent_dir'], 'anchor_caption.txt')
    if os.path.exists(caption_path):
        with open(caption_path, "r", encoding="utf-8") as f:
            anchor_captions = [line.strip() for line in f if line.strip()]
        print("Anchor_captions already exists.")
    else:
        anchor_captions = agent.caption_image(base_dataset, anchor_idx, p['agent_dir'])
        print("Anchor_captions was not found")

    # pseudo_labels = agent.match_query_to_anchors(base_dataset, query_idx, anchor_captions)
    # targets = torch.tensor(train_dataset.dataset.targets)
    # targets[query_matrix] = pseudo_labels
    # train_dataset.dataset.targets = targets.tolist()
    # query_matrix = statistics(query_matrix, query_target, query_pre, pseudo_labels)

    print(colored('Starting main loop', 'blue'))
    for epoch in range(0, p['epochs']):
        print(colored('Epoch %d/%d' % (epoch + 1, p['epochs']), 'yellow'))
        print(colored('-' * 10, 'yellow'))

        # Adjust lr
        lr = adjust_learning_rate(p, optimizer, epoch)
        print('Adjusted learning rate to {:.5f}'.format(lr))

        # Perform self-labeling
        print('Train ...')

        prototypes = cal_prototypes(model, train_dataset, anchor_idx)
        prototypes = prototypes.cuda()

        agent_train(train_dataloader, model, criterion, optimizer, epoch, query_matrix, prototypes)

        # Evaluate (To monitor progress - Not for validation)
        print('Evaluate ...')
        predictions = get_predictions(p, val_dataloader, model)
        clustering_stats = hungarian_evaluate(0, predictions, compute_confusion_matrix=False)
        print(clustering_stats)

        # # Checkpoint
        # print('Checkpoint ...')
        # torch.save({'optimizer': optimizer.state_dict(), 'model': model.state_dict(),
        #             'epoch': epoch + 1}, p['selflabel_checkpoint'])
        # torch.save(model.module.state_dict(), p['selflabel_model'])



if __name__ == "__main__":
    main()


#
# 0.3   7639                          determines    correctly   ACC
#               labels                                          91
#               Qwen3-VL-2B-Instruct    5519        5333        85
#               Qwen3-VL-4B-Instruct    6179        5970        87
#               Qwen3-VL-8B-Instruct    7203        6723        90
# 0.4   3822
#               labels                                          89
#               Qwen3-VL-2B-Instruct    2661        2570        86
#               Qwen3-VL-4B-Instruct    3015        2898        88
#               Qwen3-VL-8B-Instruct    3554        3296        89

# 0.5
#               labels                                          88