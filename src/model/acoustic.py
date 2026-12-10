import torch
from nemo_text_processing.text_normalization.normalize import Normalizer
from speechbrain.inference.TTS import Tacotron2

ACRONYMS = {
    "HSE": "aitch ess ee",
    "NACA": "en ay see ay",
}  # add acronyms here


class AcousticModel:
    def __init__(self, device, savedir="data/pretrained/tacotron2-ljspeech"):
        self.normalizer = Normalizer(input_case="cased", lang="en")
        self.model = Tacotron2.from_hparams(
            source="speechbrain/tts-tacotron2-ljspeech",
            savedir=savedir,
            run_opts={"device": device},
        )
        self.model.hparams.model.decoder.max_decoder_steps = 10000
        self.model.eval()

    @torch.no_grad()
    def __call__(self, text):
        for acronym, pronunciation in ACRONYMS.items():
            text = text.replace(acronym, pronunciation)
        text = self.normalizer.normalize(text, verbose=False)
        mel, _, _ = self.model.encode_text(text)
        return mel
