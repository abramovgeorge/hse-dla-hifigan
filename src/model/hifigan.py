from torch import nn


class HiFiGAN(nn.Module):
    def __init__(self, generator, mpd, msd):
        super().__init__()
        self.generator = generator
        self.mpd = mpd
        self.msd = msd

    def forward(self, spectrogram, **batch):
        return {"fake_audio": self.generator(spectrogram)}

    def discriminator(self, audio):
        return self.mpd(audio) + self.msd(audio)

    def __str__(self):
        """
        Model prints with the number of parameters.
        """
        all_parameters = sum([p.numel() for p in self.parameters()])
        trainable_parameters = sum(
            [p.numel() for p in self.parameters() if p.requires_grad]
        )

        result_info = super().__str__()
        result_info = result_info + f"\nAll parameters: {all_parameters}"
        result_info = result_info + f"\nTrainable parameters: {trainable_parameters}"

        return result_info
