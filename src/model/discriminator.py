import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm, weight_norm


class PeriodDiscriminator(nn.Module):
    def __init__(
        self, period, num_channels=64, num_layers=5, stride=3, kernel_size=(5, 1)
    ):
        super().__init__()
        self.period = period

        channels = [1] + [num_channels * 2**i for i in range(num_layers)]
        strides = [stride] * (num_layers - 1) + [1]

        self.layers = nn.ModuleList(
            nn.Sequential(
                weight_norm(
                    nn.Conv2d(
                        in_channels,
                        out_channels,
                        kernel_size,
                        (cur_stride, 1),
                        (kernel_size[0] // 2, 0),
                    )
                ),
                nn.LeakyReLU(),
            )
            for in_channels, out_channels, cur_stride in zip(
                channels, channels[1:], strides
            )
        )
        self.out = weight_norm(nn.Conv2d(channels[-1], 1, (3, 1), padding=(1, 0)))

    def forward(self, wav):
        batch, channels, length = wav.shape
        wav = F.pad(wav, (0, (-length) % self.period))

        x = wav.reshape(batch, channels, -1, self.period)
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x)

        return self.out(x).flatten(1), features


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self, periods=[2, 3, 5, 7, 11], **kwargs):
        super().__init__()
        self.discriminators = nn.ModuleList(
            PeriodDiscriminator(period, **kwargs) for period in periods
        )

    def forward(self, wav):
        return [discriminator(wav) for discriminator in self.discriminators]


class ScaleDiscriminator(nn.Module):
    def __init__(
        self,
        num_channels=64,
        num_layers=5,
        stride=3,
        kernel_size=15,
        groups=4,
        use_spectral_norm=False,
    ):
        super().__init__()
        norm = spectral_norm if use_spectral_norm else weight_norm

        channels = [1] + [num_channels * 2**i for i in range(num_layers)]
        strides = [stride] * (num_layers - 1) + [1]
        layer_groups = [1] + [groups] * (num_layers - 1)

        self.layers = nn.ModuleList(
            nn.Sequential(
                norm(
                    nn.Conv1d(
                        in_channels,
                        out_channels,
                        kernel_size,
                        stride=cur_stride,
                        padding=kernel_size // 2,
                        groups=cur_groups,
                    )
                ),
                nn.LeakyReLU(),
            )
            for in_channels, out_channels, cur_stride, cur_groups in zip(
                channels, channels[1:], strides, layer_groups
            )
        )

        self.out = norm(nn.Conv1d(channels[-1], 1, kernel_size=3, padding=1))

    def forward(self, wav):
        x = wav
        features = []
        for layer in self.layers:
            x = layer(x)
            features.append(x)

        return self.out(x).flatten(1), features


class MultiScaleDiscriminator(nn.Module):
    def __init__(self, num_scales=3, use_spectral_norm=True, **kwargs):
        super().__init__()
        self.discriminators = nn.ModuleList(
            ScaleDiscriminator(
                use_spectral_norm=use_spectral_norm and i == 0,
                **kwargs,
            )
            for i in range(num_scales)
        )
        self.pool = nn.AvgPool1d(kernel_size=4, stride=2, padding=1)

    def forward(self, wav):
        outputs = []
        for i, discriminator in enumerate(self.discriminators):
            if i > 0:
                wav = self.pool(wav)
            outputs.append(discriminator(wav))
        return outputs
