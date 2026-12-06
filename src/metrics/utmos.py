import torch
from torch import Tensor

from src.metrics.base_metric import BaseMetric


class UTMOSMetric(BaseMetric):
    def __init__(self, sample_rate, device="auto", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample_rate = sample_rate
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.predictor = (
            torch.hub.load(
                "tarepan/SpeechMOS:v1.2.0",
                "utmos22_strong",
                trust_repo=True,
            )
            .to(self.device)
            .eval()
        )

    @torch.no_grad()
    def __call__(self, fake_audio: Tensor, audio_length: Tensor, **kwargs):
        scores = []
        for wav, length in zip(fake_audio, audio_length):
            wav = wav[..., : int(length)].to(self.device)
            scores.append(self.predictor(wav, sr=self.sample_rate))

        return torch.cat(scores).mean().item()
