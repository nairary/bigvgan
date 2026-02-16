import torch
from torch.utils.data import Dataset

from src.utils.spectrogram import mel_spectrogram


class VocoderDataset(Dataset):
    def __init__(
        self,
        dataset_length: int = 256,
        sample_rate: int = 22050,
        n_mels: int = 80,
        segment_size: int = 8192,
        f0_min: float = 60.0,
        f0_max: float = 600.0,
        noise_std: float = 0.01,
    ):
        self.dataset_length = dataset_length
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.segment_size = segment_size
        self.f0_min = f0_min
        self.f0_max = f0_max
        self.noise_std = noise_std

    def __len__(self):
        return self.dataset_length

    def _sample_waveform(self) -> torch.Tensor:
        t = torch.linspace(0, self.segment_size / self.sample_rate, self.segment_size)
        f0 = torch.empty(1).uniform_(self.f0_min, self.f0_max).item()

        waveform = 0.6 * torch.sin(2 * torch.pi * f0 * t)
        waveform = waveform + 0.3 * torch.sin(2 * torch.pi * 2 * f0 * t)
        waveform = waveform + 0.1 * torch.sin(2 * torch.pi * 3 * f0 * t)
        waveform = waveform + self.noise_std * torch.randn_like(waveform)
        waveform = torch.clamp(waveform, -1.0, 1.0)
        return waveform.unsqueeze(0)

    def __getitem__(self, idx: int):
        waveform = self._sample_waveform()
        melspec = mel_spectrogram(
            waveform,
            sample_rate=self.sample_rate,
            n_mels=self.n_mels,
        )
        return {
            "waveform": waveform,
            "waveform_length": waveform.shape[-1],
            "melspec": melspec.squeeze(0),
            "melspec_length": melspec.shape[-1],
        }
