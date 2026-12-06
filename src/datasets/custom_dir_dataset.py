from pathlib import Path

from torch.utils.data import Dataset


class CustomDirDataset(Dataset):
    def __init__(self, data_dir):
        transcription_dir = Path(data_dir) / "transcriptions"
        self._index = []

        for path in transcription_dir.iterdir():
            if path.suffix == ".txt" and path.is_file():
                with path.open(encoding="utf-8") as file:
                    text = file.read().strip()
                self._index.append({"id": path.stem, "text": text})

    def __len__(self):
        return len(self._index)

    def __getitem__(self, index):
        return self._index[index]
