import torch
import torch.nn as nn
import torch.nn.functional as F
EPS=1e-8


class MaskedCrossEntropyLoss(nn.Module):
    def __init__(self):
        super(MaskedCrossEntropyLoss, self).__init__()

    def forward(self, input, target, mask, weight, reduction='mean'):
        if not (mask != 0).any():
            raise ValueError('Mask in MaskedCrossEntropyLoss is all zeros.')
        target = torch.masked_select(target, mask)
        b, c = input.size()
        n = target.size(0)
        input = torch.masked_select(input, mask.view(b, 1)).view(n, c)
        return F.cross_entropy(input, target, weight=weight, reduction=reduction)


class AgentLoss(nn.Module):
    def __init__(self, apply_class_balancing):
        super(AgentLoss, self).__init__()
        self.loss = MaskedCrossEntropyLoss()
        self.softmax = nn.Softmax(dim=1)
        self.apply_class_balancing = apply_class_balancing

    def CrossEntropy(self, anchors_strong, labels, mask):
        b, c = self.softmax(anchors_strong).size()
        target_masked = torch.masked_select(labels, mask.squeeze())
        n = target_masked.size(0)

        # Inputs are strongly augmented anchors
        input_ = anchors_strong

        # Class balancing weights
        if self.apply_class_balancing:
            idx, counts = torch.unique(target_masked, return_counts=True)
            freq = 1 / (counts.float() / n)
            weight = torch.ones(c).cuda()
            weight[idx] = freq

        else:
            weight = None

        # Loss
        loss = self.loss(input_, labels, mask, weight=weight, reduction='mean')

        return loss


    def SupConLoss(
            self,
            output_weak_feats,
            output_strong_feats,
            labels,
            mask,
            temperature=0.1,
    ):
        """
        output_weak_feats: (B, D)
        output_strong_feats: (B, D)
        labels: (B,)
        mask: (B,) bool, True for edge samples
        """

        device = output_weak_feats.device

        # 1. select edge samples
        idx = torch.where(mask)[0]
        if idx.numel() < 2:
            return torch.tensor(0.0, device=device)

        z_w = F.normalize(output_weak_feats[idx], dim=1)
        z_s = F.normalize(output_strong_feats[idx], dim=1)
        y = labels[idx]

        # 2. concatenate views
        # shape: (2N, D)
        z = torch.cat([z_w, z_s], dim=0)

        # shape: (2N,)
        y = torch.cat([y, y], dim=0)

        N = z.size(0)

        # 3. similarity matrix
        sim = torch.matmul(z, z.T) / temperature
        max_sim = torch.max(sim, dim=1, keepdim=True)[0]
        sim = sim - max_sim.detach()
        # sim = sim - torch.max(sim, dim=1, keepdim=True)[0]  # stability

        # 4. masks
        label_mask = torch.eq(y.view(-1, 1), y.view(1, -1)).float().to(device)
        self_mask = torch.eye(N, device=device)
        label_mask = label_mask * (1 - self_mask)

        # 5. denominator mask (exclude self)
        exp_sim = torch.exp(sim) * (1 - self_mask)

        # 6. log-prob
        log_prob = sim - torch.log(exp_sim.sum(dim=1, keepdim=True) + 1e-8)

        # 7. mean over positives
        mean_log_prob_pos = (label_mask * log_prob).sum(dim=1) / (
                label_mask.sum(dim=1) + 1e-8
        )

        loss = -mean_log_prob_pos.mean()
        return loss

    def ProConLoss(
            self,
            feats,
            prototypes,
            labels,
            mask,
            tau=0.1,
    ):
        z = feats[mask]
        y = labels[mask]

        z = F.normalize(z, dim=1)
        prototypes = F.normalize(prototypes, dim=1).detach()

        sim = torch.matmul(z, prototypes.T) / tau
        loss = F.cross_entropy(sim, y)

        return loss
