import torch
from torch import nn
from torch.nn import functional as F

from scratch_caption.models import S2VT


class CausalTemporal(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(512)
        self.down = nn.Linear(512, 64)
        self.conv = nn.Conv1d(64, 64, 3, groups=64)
        self.up = nn.Linear(64, 512)

    def forward(self, features):
        z = F.gelu(self.down(self.norm(features))).transpose(1, 2)
        z = F.gelu(self.conv(F.pad(z, (2, 0)))).transpose(1, 2)
        return features + self.up(z)


class TemporalS2VT(S2VT):
    def __init__(self, vocab_size, config):
        super().__init__(vocab_size, config)
        self.temporal = CausalTemporal()

    def start(self, features):
        return super().start(self.temporal(features))


def build_s2vt(vocab_size, config, seed=17, temporal=False):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = TemporalS2VT(vocab_size, config) if temporal else S2VT(vocab_size, config)
    model.requires_grad_(True)
    model._initialization = 'random'
    return model
