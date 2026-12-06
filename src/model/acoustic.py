import torch
from speechbrain.inference.TTS import Tacotron2


class AcousticModel:
    def __init__(self, device, savedir="data/pretrained/tacotron2-ljspeech"):
        self.model = Tacotron2.from_hparams(
            source="speechbrain/tts-tacotron2-ljspeech",
            savedir=savedir,
            run_opts={"device": device},
        )
        self.model.eval()

    @torch.no_grad()
    def __call__(self, text):
        mel, _, _ = self.model.encode_text(text)
        return mel
