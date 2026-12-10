import random

import torch
import torch.nn.functional as F
from torch import nn


class MelSmoothing(nn.Module):
    def __init__(self, n_time=6, n_freq=3, p_g=2 / 3):
        super().__init__()
        self.n_time = n_time
        self.n_freq = n_freq
        self.p_g = p_g

    def sample_size(self, n):
        if random.random() < self.p_g:
            return 1
        return random.randrange(3, 2 * n, 2)

    def get_weights(self, size):
        center = (size + 1) // 2
        t = torch.arange(1, size + 1)
        weights = center - (t - center).abs()
        return weights / center**2

    def forward(self, mel):
        time_size = self.sample_size(self.n_time)
        freq_size = self.sample_size(self.n_freq)
        time_weights = self.get_weights(time_size)
        freq_weights = self.get_weights(freq_size)
        H = torch.outer(freq_weights, time_weights)[None, None].to(mel)

        mel = F.pad(
            mel.unsqueeze(1),
            (
                time_size // 2,
                time_size // 2,
                freq_size // 2,
                freq_size // 2,
            ),
            mode="replicate",
        )
        return F.conv2d(mel, H).squeeze(1)
