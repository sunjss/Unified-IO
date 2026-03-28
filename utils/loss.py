import torch
import torch.nn as nn
import torch.nn.functional as F



class LossWraper(nn.Module):
    def __init__(self):
        super(LossWraper, self).__init__()
    

    def forward(self, pred, target, edge_x=None, edge_y=None, nc=None):
        if nc is None:
            nc = pred.shape[-1]
        if target.ndim < 2:
            target_oh = F.one_hot(target, num_classes=nc)
        else:
            target_oh = target
        target_oh = target_oh.type(torch.float32)
        pred_exp = torch.exp(pred)
        mask = target_oh.sum(0) != 0
        avg_pred = target_oh.T @ pred_exp
        avg_pred = avg_pred[mask] / target_oh.sum(0)[mask].unsqueeze(-1)
        pred_d = torch.cdist(pred_exp, avg_pred, p=1)
        pred_inner = (pred_d * target_oh[..., mask]).sum()
        if pred_d.shape[-1] > 1:
            pred_intra = (pred_d * (1 - target_oh[..., mask])).sum() / (pred_d.shape[-1] - 1)
            pred_intra = pred_d.shape[0] * 2 - pred_intra
        else:
            pred_intra = 0
        return (pred_inner + pred_intra) / pred_d.shape[0]
    


class FinetuneLossWraper(nn.Module):
    def __init__(self, loss):
        super(FinetuneLossWraper, self).__init__()
        self.loss = loss
    

    def forward(self, pred, target, nc):
        permutate_input = pred
        return self.loss(permutate_input, target)



def weighted_cross_entropy(pred, true):
    """Weighted cross-entropy for unbalanced classes.
    """
    # calculating label weights for weighted loss computation
    V = true.size(0)
    n_classes = pred.shape[1] if pred.ndim > 1 else 2
    label_count = torch.bincount(true)
    label_count = label_count[label_count.nonzero(as_tuple=True)].squeeze()
    cluster_sizes = torch.zeros(n_classes, device=pred.device).long()
    cluster_sizes[torch.unique(true)] = label_count
    weight = (V - cluster_sizes).float() / V
    weight *= (cluster_sizes > 0).float()
    # multiclass
    if pred.ndim > 1:
        # pred = F.log_softmax(pred, dim=-1)
        return F.nll_loss(pred, true, weight=weight)
    # binary
    else:
        return F.binary_cross_entropy_with_logits(pred, true.float(),
                                                  weight=weight[true])


def bcelogits_loss(y_pred, labels, label_index, num_nodes):
    y_pred = y_pred[label_index[0], label_index[1]].flatten()
    return F.binary_cross_entropy_with_logits(y_pred, labels)


def float_bcelogits_loss(y_pred, labels):
    return F.binary_cross_entropy_with_logits(y_pred, labels.type(torch.float32))


def auc_loss(y_pred, labels, label_index, num_nodes):
    pos_edge_index = label_index[:, labels == 1]
    pos_out = y_pred[pos_edge_index[0], pos_edge_index[1]].view(-1, 1)

    num_pos_edges = pos_edge_index.shape[1]
    neg_edge_index = label_index[:, num_pos_edges:]
    neg_out = y_pred[neg_edge_index[0], neg_edge_index[1]].view(num_pos_edges, -1)

    return torch.square(1 - (pos_out - neg_out)).sum() / num_pos_edges