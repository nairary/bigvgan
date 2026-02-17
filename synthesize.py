import warnings
from pathlib import Path

import hydra
import torch
import torchaudio
from hydra.utils import instantiate

from src.datasets.data_utils import get_dataloaders
from src.utils.init_utils import set_random_seed
from src.utils.io_utils import ROOT_PATH

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="synthesize")
def main(config):
    set_random_seed(config.synthesize.seed)

    if config.synthesize.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.synthesize.device

    dataloaders, batch_transforms = get_dataloaders(config, device)

    partition = config.synthesize.partition
    if partition not in dataloaders:
        raise ValueError(
            f"Partition '{partition}' is missing in datasets config. Available: {list(dataloaders.keys())}"
        )

    model = instantiate(config.model).to(device)
    checkpoint_path = config.synthesize.from_pretrained
    if checkpoint_path is None:
        raise ValueError("Set synthesize.from_pretrained to a checkpoint path")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.eval()

    output_dir = ROOT_PATH / config.synthesize.output_dir
    output_dir.mkdir(exist_ok=True, parents=True)

    with torch.no_grad():
        for batch in dataloaders[partition]:
            if config.synthesize.get("device_tensors") is not None:
                for tensor_name in config.synthesize.device_tensors:
                    if tensor_name in batch:
                        batch[tensor_name] = batch[tensor_name].to(device)

            if batch_transforms is not None and batch_transforms.get("inference") is not None:
                for transform_name in batch_transforms["inference"].keys():
                    batch[transform_name] = batch_transforms["inference"][transform_name](
                        batch[transform_name]
                    )

            outputs = model(**batch)
            waveform_hat = outputs["waveform_hat"].detach().cpu()

            utt_ids = batch.get("utt_id")
            if utt_ids is None:
                utt_ids = [f"item_{i}" for i in range(waveform_hat.size(0))]

            for i, utt_id in enumerate(utt_ids):
                wav = waveform_hat[i]
                save_path = Path(output_dir) / f"{utt_id}.wav"
                torchaudio.save(
                    str(save_path),
                    wav,
                    sample_rate=config.datasets[partition].sample_rate,
                )

    print(f"Saved synthesized audio to: {output_dir}")


if __name__ == "__main__":
    main()
