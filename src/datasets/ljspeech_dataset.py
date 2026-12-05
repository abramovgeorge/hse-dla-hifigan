import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torchaudio
import wget
from tqdm import tqdm

from src.datasets.base_dataset import BaseDataset
from src.utils.io_utils import ROOT_PATH


class LJSpeechDataset(BaseDataset):
    def __init__(self, part, seed, val_len=0.1, data_dir=None, *args, **kwargs):
        assert part in ["train", "val"]

        self._seed = seed
        self._val_len = val_len

        if data_dir is None:
            data_dir = ROOT_PATH / "data" / "datasets" / "LJSpeech-1.1"
            data_dir.mkdir(exist_ok=True, parents=True)
        self._data_dir = Path(data_dir)

        if not (self._data_dir / "metadata.csv").is_file():
            self._load_dataset()

        index = self._get_or_load_index(part)

        super().__init__(index, *args, **kwargs)

    def _load_dataset(self):
        self._data_dir.mkdir(parents=True, exist_ok=True)
        arch_path = self._data_dir / "LJSpeech-1.1.tar.bz2"
        wget.download(
            "https://data.keithito.com/data/speech/LJSpeech-1.1.tar.bz2",
            str(arch_path),
        )
        shutil.unpack_archive(arch_path, self._data_dir)
        for path in (self._data_dir / "LJSpeech-1.1").iterdir():
            shutil.move(str(path), str(self._data_dir / path.name))
        os.remove(str(arch_path))
        shutil.rmtree(str(self._data_dir / "LJSpeech-1.1"))

    def _get_or_load_index(self, part):
        index_path = self._data_dir / f"{part}_index.json"
        if index_path.exists():
            with index_path.open() as f:
                index = json.load(f)
        else:
            index = self._create_index(part)
            with index_path.open("w") as f:
                json.dump(index, f, indent=2)
        return index

    def _create_index(self, part):
        data_dir = Path(self._data_dir).resolve()
        metadata = pd.read_csv(
            data_dir / "metadata.csv",
            sep="|",
            header=None,
            names=["id", "raw_text", "text"],
        ).sort_values("id")

        order = np.random.default_rng(self._seed).permutation(len(metadata))
        val_size = max(1, int(len(order) * self._val_len))
        idx = order[val_size:] if part == "train" else order[:val_size]

        index = []
        for row in metadata.iloc[idx].itertuples(index=False):
            wav_path = data_dir / "wavs" / f"{row.id}.wav"
            t_info = torchaudio.info(str(wav_path))
            length = t_info.num_frames / t_info.sample_rate
            index.append(
                {
                    "path": str(wav_path.absolute().resolve()),
                    "text": row.text,
                    "audio_len": length,
                }
            )

        return index
