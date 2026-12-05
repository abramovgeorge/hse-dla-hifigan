import torch
import torch.nn as nn
import torch.nn.functional as F


class MelLoss(nn.Module):
    def __init__(self, mel_spectrogram, log_mel):
        super().__init__()
        self.mel_spectrogram = mel_spectrogram
        self.log_mel = log_mel

    def forward(self, real_audio, fake_audio):
        with torch.no_grad():
            real_mel = self.log_mel(self.mel_spectrogram(real_audio))
        fake_mel = self.log_mel(self.mel_spectrogram(fake_audio))
        return F.l1_loss(fake_mel, real_mel)


class HiFiGANLoss(nn.Module):
    def __init__(self, mel_loss, lambda_fm=2.0, lambda_mel=45.0):
        super().__init__()
        self.mel_loss = mel_loss
        self.lambda_fm = lambda_fm
        self.lambda_mel = lambda_mel

    def discriminator(self, real_outputs, fake_outputs, **batch):
        return sum(
            (real_scores - 1).square().mean() + fake_scores.square().mean()
            for (real_scores, _), (fake_scores, _) in zip(real_outputs, fake_outputs)
        )

    def forward(self, audio, fake_audio, real_outputs, fake_outputs, **batch):
        loss_adv = sum(
            (fake_scores - 1).square().mean() for fake_scores, _ in fake_outputs
        )
        loss_fm = sum(
            F.l1_loss(fake_feature, real_feature.detach())
            for (_, real_features), (_, fake_features) in zip(
                real_outputs, fake_outputs
            )
            for real_feature, fake_feature in zip(real_features, fake_features)
        )
        loss_mel = self.mel_loss(audio, fake_audio)

        return {
            "loss": loss_adv + self.lambda_fm * loss_fm + self.lambda_mel * loss_mel,
            "loss_adv": loss_adv,
            "loss_fm": loss_fm,
            "loss_mel": loss_mel,
        }
