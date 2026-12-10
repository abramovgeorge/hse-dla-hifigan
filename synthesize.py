import warnings

import hydra
import torch
from hydra.utils import instantiate
from torch.utils.data import DataLoader

from src.model.acoustic import AcousticModel
from src.trainer import Inferencer
from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    """
    Main script for synthesis. Instantiates the model, metrics, and
    dataloaders. Runs acoustic model to generate mel spectrograms and then runs trained model checkpoint to generate waveforms.

    Args:
        config (DictConfig): hydra experiment config.
    """
    set_random_seed(config.inferencer.seed)

    if config.inferencer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.inferencer.device

    if config.text is not None:
        data = [{"id": "output", "text": config.text}]
    else:
        data = instantiate(config.datasets)

    dataloader = DataLoader(data, batch_size=1, shuffle=False)

    # build model architecture, then print to console
    model = instantiate(config.model).to(device)
    print(model)

    acoustic_model = (
        None if config.datasets.resynthesize else AcousticModel(device=device)
    )

    # save_path for model predictions
    save_path = ROOT_PATH / "data" / "saved" / config.inferencer.save_path
    save_path.mkdir(exist_ok=True, parents=True)

    inferencer = Inferencer(
        model=model,
        config=config,
        device=device,
        dataloaders={"inference": dataloader},
        acoustic_model=acoustic_model,
        metrics={"inference": []},
        batch_transforms={"inference": None},
        save_path=save_path,
        skip_model_load=False,
    )

    logs = inferencer.run_inference()

    for part in logs.keys():
        for key, value in logs[part].items():
            full_key = part + "_" + key
            print(f"    {full_key:15s}: {value}")


if __name__ == "__main__":
    main()
