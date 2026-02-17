import torch


def _pad_1d(tensors: list[torch.Tensor], pad_value: float = 0.0) -> torch.Tensor:
    max_len = max(t.shape[-1] for t in tensors)
    output = torch.full((len(tensors), tensors[0].shape[0], max_len), pad_value)
    for i, tensor in enumerate(tensors):
        output[i, :, : tensor.shape[-1]] = tensor
    return output


def collate_fn(dataset_items: list[dict]):
    result_batch = {}

    if "waveform" in dataset_items[0]:
        result_batch["waveform"] = _pad_1d([item["waveform"] for item in dataset_items])
        result_batch["waveform_length"] = torch.tensor(
            [item["waveform_length"] for item in dataset_items], dtype=torch.long
        )

    if "melspec" in dataset_items[0]:
        result_batch["melspec"] = _pad_1d([item["melspec"] for item in dataset_items])
        result_batch["melspec_length"] = torch.tensor(
            [item["melspec_length"] for item in dataset_items], dtype=torch.long
        )

    if "labels" in dataset_items[0]:
        result_batch["labels"] = torch.tensor([elem["labels"] for elem in dataset_items])

    if "data_object" in dataset_items[0]:
        result_batch["data_object"] = torch.vstack(
            [elem["data_object"] for elem in dataset_items]
        )

    if "utt_id" in dataset_items[0]:
        result_batch["utt_id"] = [item["utt_id"] for item in dataset_items]

    if "audio_path" in dataset_items[0]:
        result_batch["audio_path"] = [item["audio_path"] for item in dataset_items]

    if "transcription" in dataset_items[0]:
        result_batch["transcription"] = [item.get("transcription", "") for item in dataset_items]

    return result_batch
