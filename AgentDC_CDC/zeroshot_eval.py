"""
Zero-shot classification via VL-Embedding similarity.

Encodes K class names and all test images with Qwen3-VL-Embedding-8B,
then assigns each image to the class with the highest cosine similarity.
No CDC captions, no model fine-tuning, no generative inference.

Supported datasets: cifar10, cifar20, stl10, imagenet10, imagenetdogs
"""

import argparse
import os
import sys
import torch
import random
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn import metrics
from scipy.optimize import linear_sum_assignment

from cdc.args import parse_cfg

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from qwen3_vl_embedding import Qwen3VLEmbedder
from agent_qwen import load_images

FLAGS = argparse.ArgumentParser(description='Zero-shot VL-Embedding evaluation')
FLAGS.add_argument('--config_env',    help='Path to env config file')
FLAGS.add_argument('--config_exp',    help='Path to experiment config file')
FLAGS.add_argument('--embed_model',   type=str,
                   default='./models/Qwen3-VL-Embedding-8B')
FLAGS.add_argument('--batch_size',    type=int, default=16)
FLAGS.add_argument('--result_path',   type=str,
                   default='zeroshot_classname_results.csv',
                   help='CSV path to append results (relative to project root)')

# Class names ordered to match each dataset's label indices.
# ImageNet variants use synset IDs as folder names; mapped to readable names below.
CLASSNAMES = {
    'cifar10': [
        'airplane', 'automobile', 'bird', 'cat', 'deer',
        'dog', 'frog', 'horse', 'ship', 'truck',
    ],
    'cifar20': [
        'aquatic mammals', 'fish', 'flowers', 'food containers',
        'fruit and vegetables', 'household electrical devices',
        'household furniture', 'insects', 'large carnivores',
        'large man-made outdoor things', 'large natural outdoor scenes',
        'large omnivores and herbivores', 'medium-sized mammals',
        'non-insect invertebrates', 'people', 'reptiles',
        'small mammals', 'trees', 'vehicles 1', 'vehicles 2',
    ],
    'stl10': [
        'airplane', 'bird', 'car', 'cat', 'deer',
        'dog', 'horse', 'monkey', 'ship', 'truck',
    ],
    'imagenet10': {          # synset → readable, in folder-sorted order
        'n02056570': 'king penguin',
        'n02085936': 'Maltese dog',
        'n02128757': 'snow leopard',
        'n02690373': 'airliner',
        'n02692877': 'airship',
        'n03095699': 'container ship',
        'n04254680': 'soccer ball',
        'n04285008': 'sports car',
        'n04467665': 'tugboat',
        'n07747607': 'orange',
    },
    'imagenetdogs': {        # synset → readable, in folder-sorted order
        'n02085936': 'Maltese dog',
        'n02086646': 'Blenheim spaniel',
        'n02088238': 'basset hound',
        'n02091467': 'Norwegian elkhound',
        'n02097130': 'giant schnauzer',
        'n02099601': 'golden retriever',
        'n02101388': 'Brittany spaniel',
        'n02101556': 'clumber spaniel',
        'n02102177': 'Welsh springer spaniel',
        'n02105056': 'groenendael',
        'n02105412': 'kelpie',
        'n02105855': 'Shetland sheepdog',
        'n02107142': 'Doberman',
        'n02110958': 'pug',
        'n02112137': 'chow',
    },
}


def get_classnames(dataset_name, dataset):
    """Return class-name list aligned with the dataset's label indices."""
    entry = CLASSNAMES[dataset_name]
    if isinstance(entry, list):
        return entry
    # dict: synset → name; expand in dataset.classes (folder-sort) order
    return [entry[syn] for syn in dataset.classes]


def get_test_dataset(p):
    name = p['data']['dataset']
    if name == 'cifar10':
        from cdc.data.cifar20_dataset import CIFAR10
        return CIFAR10(p['data']['val_path'], train='test', transform=None, download=True)
    elif name == 'cifar20':
        from cdc.data.cifar20_dataset import CIFAR20
        return CIFAR20(p['data']['val_path'], train='test', transform=None, download=True)
    elif name == 'stl10':
        from cdc.data.stl10_dataset import STL10
        return STL10(p['data']['val_path'], split='test', transform=None, download=True)
    elif name in ('imagenet10', 'imagenetdogs'):
        from cdc.args import MyImageFolder
        return MyImageFolder(p['data']['val_path'], transform=None)
    else:
        raise ValueError(f'Unsupported dataset: {name}')


def get_targets(dataset):
    if hasattr(dataset, 'targets'):
        return np.array(dataset.targets)
    elif hasattr(dataset, 'labels'):
        return np.array(dataset.labels)
    else:
        return np.array([s[1] for s in dataset.samples])


def embed_texts(embedder, class_names):
    """Embed all class names in one call; returns (K, D) normalized tensor."""
    queries = [{'text': name} for name in class_names]
    with torch.no_grad():
        embs = embedder.process(queries, normalize=True)   # (K, D)
    return embs.cpu()


def embed_images(embedder, dataset, batch_size):
    """Embed all dataset images in batches; returns (N, D) normalized tensor."""
    N = len(dataset)
    all_embs = []
    for start in tqdm(range(0, N, batch_size), desc='embedding images', unit='batch'):
        indices = list(range(start, min(start + batch_size, N)))
        images = load_images(dataset, indices)            # list of PIL Images
        queries = [{'image': img} for img in images]
        with torch.no_grad():
            embs = embedder.process(queries, normalize=True)   # (B, D)
        all_embs.append(embs.cpu())
        torch.cuda.empty_cache()
    return torch.cat(all_embs, dim=0)                    # (N, D)


def hungarian_acc(pred, gt, K):
    num_correct = np.zeros((K, K))
    for c1 in range(K):
        for c2 in range(K):
            num_correct[c1, c2] = int(((pred == c1) & (gt == c2)).sum())
    row, col = linear_sum_assignment(len(gt) - num_correct)
    reordered = np.zeros_like(pred)
    for r, c in zip(row, col):
        reordered[pred == r] = c
    return float((reordered == gt).mean())


def main():
    args = FLAGS.parse_args()
    p = parse_cfg(args.config_env, args.config_exp)
    dataset_name = p['data']['dataset']

    # Dataset
    test_dataset = get_test_dataset(p)
    gt_labels    = get_targets(test_dataset)
    print(f'[{dataset_name}] test size: {len(test_dataset)}')

    # Class names
    class_names = get_classnames(dataset_name, test_dataset)
    K = len(class_names)
    print(f'[{dataset_name}] {K} classes: {class_names}')

    # Load embedding model
    print(f'Loading embedding model from {args.embed_model}')
    embedder = Qwen3VLEmbedder(
        model_name_or_path=args.embed_model,
        torch_dtype=torch.float16,
    )

    # Embed class names  (K, D)
    print('Embedding class names...')
    text_embs = embed_texts(embedder, class_names)

    # Embed all images  (N, D)
    img_embs = embed_images(embedder, test_dataset, batch_size=args.batch_size)

    # Cosine similarity → argmax → predicted label
    sim = img_embs @ text_embs.T          # (N, K), both already L2-normalised
    pred_labels = sim.argmax(dim=1).numpy()

    # Metrics
    acc = hungarian_acc(pred_labels, gt_labels, K)
    nmi = metrics.normalized_mutual_info_score(gt_labels, pred_labels)
    ari = metrics.adjusted_rand_score(gt_labels, pred_labels)

    print(f'[{dataset_name}] ACC={acc*100:.2f}%  NMI={nmi*100:.2f}%  ARI={ari*100:.2f}%')

    # Save
    result_path = os.path.join(parent_dir, args.result_path)
    row = {
        'dataset':    dataset_name,
        'ACC':        round(acc * 100, 2),
        'NMI':        round(nmi * 100, 2),
        'ARI':        round(ari * 100, 2),
        'n_test':     len(test_dataset),
        'embed_model': os.path.basename(args.embed_model),
    }
    file_exists = os.path.isfile(result_path)
    pd.DataFrame([row]).to_csv(result_path, mode='a', index=False, header=not file_exists)
    print(f'[{dataset_name}] Saved to {result_path}')


if __name__ == '__main__':
    seed = 1024
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    main()
