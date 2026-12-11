import argparse
from pathlib import Path

import torchaudio

from src.metrics import UTMOSMetric


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predicted-dir", type=Path, required=True)
    args = parser.parse_args()

    predicted_paths = []
    for path in args.predicted_dir.iterdir():
        if path.is_file() and path.suffix == ".wav":
            predicted_paths.append(path)

    if len(predicted_paths) == 0:
        raise ValueError("No predicted .wav files found")

    sample_rate = 22050
    metric = UTMOSMetric(sample_rate=sample_rate)
    total_score = 0.0

    for predicted_path in sorted(predicted_paths):
        audio, sr = torchaudio.load(predicted_path)
        audio = audio.mean(dim=0, keepdim=True)
        if sr != sample_rate:
            audio = torchaudio.functional.resample(audio, sr, sample_rate)

        score = metric(
            fake_audio=audio.unsqueeze(0),
            audio_length=[audio.shape[-1]],
        )
        total_score += score
        print(f"{predicted_path.name}: {score}")

    print(f"Mean UTMOS: {total_score / len(predicted_paths)}")


if __name__ == "__main__":
    main()
