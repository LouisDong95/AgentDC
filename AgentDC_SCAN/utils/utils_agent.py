import torch
import torch.nn.functional as F
from utils.evaluate_utils import get_predictions, matching
from utils.utils import cal_entropy


def select_center_anchors(features, prob, conf_thresh=0.99):
    """
    features: (N, D)
    prob: (N, K) softmax output
    return:
        anchors: dict {cluster_id: sample_idx}
    """
    N, K = prob.shape

    # 1. 置信度 & 预测类别
    conf, pred = prob.max(dim=1)
    mask = conf > conf_thresh

    anchors = []
    prototypes = []
    for c in range(K):
        idx = torch.where((pred == c) & mask)[0]
        if idx.numel() == 0:
            continue

        # 2. cluster prototype (feature space)
        proto = features[idx].mean(dim=0, keepdim=True)  # (1, D)

        # 3. 找最接近 prototype 的topk样本
        sim = F.cosine_similarity(features[idx], proto, dim=1)
        anchor_idx = idx[torch.topk(sim, 10)[1]]

        anchors.append(anchor_idx.tolist())  # 只返回 idx
        prototypes.append(proto)
    return anchors


def get_idx(p, base_dataloader, train_dataset, model, args):
    predictions, features = get_predictions(p, base_dataloader, model, True)
    predictions = predictions[0]

    _, query_matrix = cal_entropy(predictions['probabilities'], args.threshold)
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
