import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment


def select_center_anchors(features, prob, topk=10):
    N, K = prob.shape
    conf, pred = prob.max(dim=1)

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

def get_idx(predictions, features, train_dataset, qure_percentage):
    _, query_matrix = cal_entropy(predictions['probabilities'], qure_percentage)
    query_pre = predictions['predictions'][query_matrix]

    mapping_labels = matching(predictions['targets'], predictions['predictions']).detach().cpu()
    train_dataset.dataset.targets = mapping_labels.tolist()
    query_target = mapping_labels[query_matrix]

    anchor_idx = select_center_anchors(features, predictions['probabilities'])

    return query_matrix, query_pre, query_target, anchor_idx


def statistics(query_matrix, query_target, query_pre, pseudo_labels):
    pseudo_labels = torch.tensor(pseudo_labels)
    query_pre = torch.tensor(query_pre)
    query_target = torch.tensor(query_target)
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

    print(f"The number of high entropy samples: {sum(query_matrix)}, Where the agent determines the number of samples: {num_valid}.  uncertain:{num_neg}.\n"
          f"After removing uncertain samples, compared to the true labels, the original model correctly predicted number is {(query_pre[valid_mask] == query_target[valid_mask]).sum()}, "
          f"while the agent correctly predicted number is {(pseudo_labels[valid_mask] == query_target[valid_mask]).sum()}.")
    return pseudo_mask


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
    return prototypes


def cal_entropy(probs, top_percent=0.1, eps=1e-8):
    entropy = -torch.sum(probs * torch.log(probs + eps), dim=1)
    num = entropy.size(0)
    k = max(1, int(num * top_percent))  # 确保至少选取一个
    _, indices = torch.topk(entropy, k)
    idx = torch.zeros_like(entropy, dtype=torch.bool)
    idx[indices] = True
    return entropy, idx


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