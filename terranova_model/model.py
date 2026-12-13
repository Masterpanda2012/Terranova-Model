"""Terranova flight classifier v1: the PRD's tiny CNN (23,714 parameters)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyCNN(nn.Module):
    """3 x 64 x 64 cut-out (previous, current, difference; in units of noise sigma)
    -> logits for [artifact, real object]."""

    def __init__(self, chans=(3, 16, 32, 64)):
        super().__init__()
        layers = []
        for cin, cout in zip(chans[:-1], chans[1:]):
            layers += [nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.ReLU(inplace=True)]
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(chans[-1], 2)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(F.adaptive_avg_pool2d(x, 1), 1)
        return self.head(x)


class CalibratedModel(nn.Module):
    """What gets exported: logits / temperature -> softmax probabilities."""

    def __init__(self, net, temperature):
        super().__init__()
        self.net = net
        self.register_buffer("t", torch.tensor(float(temperature)))

    def forward(self, x):
        return torch.softmax(self.net(x) / self.t, dim=1)


def focal_loss(logits, target, gamma=2.0, alpha=0.5):
    """Focal loss (Lin et al. 2017) on 2-class logits; alpha weights the positive class.
    alpha = 0.5 because the training stream is already rebalanced to about 45% positives."""
    logp = F.log_softmax(logits, dim=1)
    logp_t = logp.gather(1, target[:, None]).squeeze(1)
    p_t = logp_t.exp()
    a_t = torch.where(target == 1, torch.full_like(p_t, alpha), torch.full_like(p_t, 1 - alpha))
    return (-a_t * (1 - p_t) ** gamma * logp_t).mean()
