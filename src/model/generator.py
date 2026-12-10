from math import prod

import torch
from torch import nn
from torch.nn.utils.parametrizations import weight_norm


class ResBlock(nn.Module):
    def __init__(self, num_channels, kernel_size, D):
        super().__init__()
        self.layers = nn.ModuleList()

        for m_ind in range(len(D)):
            cur = list()
            for l_ind in range(len(D[m_ind])):
                cur.append(nn.LeakyReLU())
                cur.append(
                    weight_norm(
                        nn.Conv1d(
                            num_channels,
                            num_channels,
                            kernel_size,
                            dilation=D[m_ind][l_ind],
                            padding=D[m_ind][l_ind] * (kernel_size - 1) // 2,
                        )
                    )
                )
            self.layers.append(nn.Sequential(*cur))

    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)
        return x


class MRF(nn.Module):
    def __init__(self, num_channels, D, ks):
        super().__init__()

        self.nets = nn.ModuleList(ResBlock(num_channels, k, D) for k in ks)

    def forward(self, x):
        return sum(net(x) for net in self.nets) / len(self.nets)


class HiFiGANGenerator(nn.Module):
    def __init__(
        self,
        n_mels=80,
        num_channels=128,
        mrf_dilations=[[1, 1], [3, 1], [5, 1]],
        mrf_kernel_sizes=[3, 7, 11],
        kernel_sizes=[16, 16, 4, 4],
    ):
        super().__init__()

        self.upsample_factor = prod(
            k // 2 for k in kernel_sizes
        )  # used for hop length assertion in train.py

        self.proj = weight_norm(nn.Conv1d(n_mels, num_channels, 7, padding=3))
        self.layers = nn.ModuleList()

        in_channels = num_channels
        for kernel_size in kernel_sizes:
            stride = kernel_size // 2
            out_channels = in_channels // 2
            assert (kernel_size - stride) % 2 == 0
            assert out_channels > 0
            conv = nn.ConvTranspose1d(
                in_channels,
                out_channels,
                kernel_size,
                stride,
                (kernel_size - stride) // 2,
            )
            self.layers.append(
                nn.Sequential(
                    nn.LeakyReLU(),
                    weight_norm(conv),
                    MRF(
                        out_channels,
                        mrf_dilations,
                        mrf_kernel_sizes,
                    ),
                )
            )
            in_channels = out_channels

        self.out = nn.Sequential(
            nn.LeakyReLU(),
            weight_norm(
                nn.Conv1d(
                    in_channels,
                    1,
                    7,
                    padding=3,
                )
            ),
            nn.Tanh(),
        )

    def forward(self, spectrogram):
        x = self.proj(spectrogram)
        for layer in self.layers:
            x = layer(x)
        return self.out(x)
