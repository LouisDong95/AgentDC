import os
import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment
from PIL import Image


def select_center_anchors(features, prob, topk=10):
    N, K = prob.shape
    _, pred = prob.max(dim=1)

    anchors = []

    for c in range(K):
        idx = torch.where(pred == c)[0]
        if idx.numel() < topk:
            continue

        # prototype
        proto = features[idx].mean(dim=0, keepdim=True)

        # similarity
        sim = F.cosine_similarity(features[idx], proto, dim=1)

        anchor_idx = idx[torch.topk(sim, topk).indices]
        anchors.append(anchor_idx.tolist())

    return anchors

def get_idx(predictions, features, base_dataset, train_dataset, cfg, save=False, strategy='entropy'):
    if strategy == 'random':
        pool_path = os.path.join(cfg['agent_dir'], 'random_indices_pool.npy')
        query_matrix, query_show = cal_random(predictions['probabilities'], cfg['qury_percentage'], pool_path=pool_path)
    else:
        query_matrix, query_show = cal_entropy(predictions['probabilities'], cfg['qury_percentage'])
    query_pre = predictions['predictions'][query_matrix]

    mapping_labels = matching(predictions['targets'], predictions['predictions']).detach().cpu()
    train_dataset.dataset.targets = mapping_labels.tolist()
    query_target = mapping_labels[query_matrix]

    anchor_idx = select_center_anchors(features, predictions['probabilities'])

    if save:
        save_images(base_dataset, query_show.tolist(), cfg['agent_dir'])
        for i in range(len(anchor_idx)):
            save_images(base_dataset, anchor_idx[i], cfg['agent_dir'], i)
    return query_matrix, query_pre, query_target, anchor_idx


def statistics(query_matrix, query_target, query_pre, pseudo_labels):
    num_neg = (pseudo_labels == -1).sum().item()
    valid_mask = pseudo_labels != -1
    num_valid = valid_mask.sum().item()

    pseudo_mask = query_matrix.clone()
    # 找到 query_matrix == True 的索引
    true_indices = torch.nonzero(query_matrix, as_tuple=False).squeeze(1)

    # 找到 pseudo_labels == -1 的位置（在 true_indices 中的相对位置）
    invalid_rel = (pseudo_labels == -1)

    # 对应的原始索引
    invalid_abs = true_indices[invalid_rel]

    # 置 False
    pseudo_mask[invalid_abs] = False

    query_bef = (query_pre[valid_mask] == query_target[valid_mask]).sum()/num_valid
    query_aft = (pseudo_labels[valid_mask] == query_target[valid_mask]).sum()/num_valid
    print(f"The number of high entropy samples: {sum(query_matrix)}, Where the agent determines the number of samples: {num_valid}.  uncertain:{num_neg}.\n"
          f"After removing uncertain samples, compared to the true labels, the original model correctly predicted number is {query_bef}, "
          f"while the agent correctly predicted number is {query_aft}.")
    return pseudo_mask, {'query_bef': round(query_bef.item(),2), 'query_aft':round(query_aft.item(),2)}


def cal_prototypes(model, dataset, anchor_idx):
    prototypes = []
    model.eval()
    for anchors in anchor_idx:
        anc = [dataset[idx]['image'] for idx in anchors]
        anc = torch.stack(anc, 0).to('cuda')
        anc_feats = model(anc, 'agent')['features']
        anc_feats = torch.mean(anc_feats, dim=0)
        prototypes.append(anc_feats)
    prototypes = torch.stack(prototypes, dim=0)  # (K, 128)
    return prototypes.cuda().detach()


def cal_random(probs, top_percent=0.1, pool_path=None):
    """Random sampling with optional nested-subset support.

    pool_path: path to .npy storing the full shuffled index order.
      - First call (max ratio): generates the order and saves it.
      - Subsequent calls (lower ratios): loads the order and takes first k,
        guaranteeing that smaller sets are strict subsets of larger ones.
    """
    num = probs.size(0)
    k = max(1, int(num * top_percent))
    if pool_path and os.path.exists(pool_path):
        all_indices = torch.from_numpy(np.load(pool_path))
    else:
        all_indices = torch.randperm(num)
        if pool_path:
            np.save(pool_path, all_indices.numpy())
    indices = all_indices[:k]
    idx = torch.zeros(num, dtype=torch.bool)
    idx[indices] = True
    indices_show = indices[:min(100, k)]
    return idx, indices_show


def cal_entropy(probs, top_percent=0.1, eps=1e-8):
    entropy = -torch.sum(probs * torch.log(probs + eps), dim=1)
    num = entropy.size(0)
    k = max(1, int(num * top_percent))  # 确保至少选取一个
    _, indices = torch.topk(entropy, k)
    _, indices_rel = torch.topk(-entropy, k)
    _, indices_show = torch.topk(entropy, 100)
    idx = torch.zeros_like(entropy, dtype=torch.bool)
    idx[indices] = True
    return idx, indices_show


def matching(preds, labels):
    match = _hungarian_match(preds, labels, preds.max()+1, labels.max()+1)
    reordered_preds = torch.zeros(labels.size(0), dtype=preds.dtype).cuda()
    for pred_i, target_i in match:
        reordered_preds[preds == int(pred_i)] = int(target_i)

    return reordered_preds

@torch.no_grad()
def _hungarian_match(flat_preds, flat_targets, preds_k, targets_k):
    # Based on implementation from IIC
    num_samples = flat_targets.shape[0]

    assert (preds_k == targets_k)  # one to one
    num_k = preds_k
    num_correct = np.zeros((num_k, num_k))

    for c1 in range(num_k):
        for c2 in range(num_k):
            # elementwise, so each sample contributes once
            votes = int(((flat_preds == c1) * (flat_targets == c2)).sum())
            num_correct[c1, c2] = votes

    # num_correct is small
    match = linear_sum_assignment(num_samples - num_correct)
    match = np.array(list(zip(*match)))

    # return as list of tuples, out_c to gt_c
    res = []
    for out_c, gt_c in match:
        res.append((out_c, gt_c))

    return res


def save_images(dataset, indices, save_dir, anc=None):
    # ImageFolder-style datasets have class_to_idx; ImageNetSubset has only classes list
    if hasattr(dataset, 'class_to_idx'):
        idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}
    elif hasattr(dataset, 'classes'):
        idx_to_class = {i: c for i, c in enumerate(dataset.classes)}
    else:
        idx_to_class = {}
    # 获取图片数据
    if isinstance(indices, list):
        images = [dataset.get_image(idx) for idx in indices]
    else:
        images = [dataset.get_image(indices)]

    # 统一转换为 PIL Image 对象
    for i, (idx, img) in enumerate(zip(indices, images)):
        if isinstance(img, np.ndarray):
            # 针对你之前的报错，这里强制转换类型和检查维度
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8) if img.max() <= 1.01 else img.astype(np.uint8)
            # 如果是 (C, H, W) 则转为 (H, W, C)
            if img.shape[0] == 3:
                img = img.transpose(1, 2, 0)
            img_obj = Image.fromarray(img)
        elif isinstance(img, Image.Image):
            img_obj = img.convert("RGB")
        else:
            img_obj = img

        # --- 核心修改：统一缩放到 224x224 ---
        img_obj = img_obj.resize((224, 224), Image.LANCZOS)
        if hasattr(dataset, 'samples'):
            _, class_id = dataset.samples[idx]
        elif hasattr(dataset, 'imgs'):          # ImageNetSubset
            _, class_id = dataset.imgs[idx]
        else:
            class_id = dataset.targets[idx]
        class_name = idx_to_class.get(class_id, str(class_id))

        # 保存逻辑
        if anc is not None:
            save_path = os.path.join(save_dir, f"anchor_{class_name}")
            os.makedirs(save_path, exist_ok=True)
            img_obj.save(os.path.join(save_path, f"{i}.JPEG"), quality=70, optimize=True, progressive=True)
        else:
            save_path = os.path.join(save_dir, "query")
            os.makedirs(save_path, exist_ok=True)
            img_obj.save(os.path.join(save_path, f"{i}_{class_name}.JPEG"), quality=70, optimize=True, progressive=True)