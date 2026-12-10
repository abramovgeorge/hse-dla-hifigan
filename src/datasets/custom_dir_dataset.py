from pathlib import Path

import torchaudio
from torch.utils.data import Dataset


class CustomDirDataset(Dataset):
    def __init__(self, data_dir, resynthesize=False, target_sr=None, audio_to_mel=None):
        self.resynthesize = resynthesize
        self.target_sr = target_sr
        self.audio_to_mel = audio_to_mel

        transcription_dir = Path(data_dir) / "transcriptions"
        audio_dir = Path(data_dir) / "gt_audio"
        self._index = []

        for path in transcription_dir.iterdir():
            if path.suffix == ".txt" and path.is_file():
                with path.open(encoding="utf-8") as file:
                    text = file.read().strip()
                self._index.append({"id": path.stem, "text": text})
                if self.resynthesize:
                    self._index[-1]["audio_path"] = audio_dir / Path(path.stem + ".wav")

    def __len__(self):
        return len(self._index)

    def load_audio(self, path):
        audio_tensor, sr = torchaudio.load(path)
        audio_tensor = audio_tensor[0:1, :]  # remove all channels but the first
        target_sr = self.target_sr
        if sr != target_sr:
            audio_tensor = torchaudio.functional.resample(audio_tensor, sr, target_sr)
        return audio_tensor

    def __getitem__(self, index):
        item = self._index[index]
        if not self.resynthesize:
            return item
        audio = self.load_audio(item["audio_path"])
        return {
            "id": item["id"],
            "text": item["text"],
            "spectrogram": self.audio_to_mel(audio)[0],
            "audio_length": audio.shape[-1],
        }
