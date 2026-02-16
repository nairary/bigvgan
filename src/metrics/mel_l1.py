import torch

from src.metrics.base_metric import BaseMetric
from src.utils.spectrogram import mel_spectrogram


class MelL1Metric(BaseMetric):
    def __init__(self, sample_rate: int = 22050, n_mels: int = 80, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.sample_rate = sample_rate
        self.n_mels = n_mels

    def __call__(self, waveform_hat: torch.Tensor, waveform: torch.Tensor, **kwargs):
        min_len = min(waveform_hat.shape[-1], waveform.shape[-1])
        waveform_hat = waveform_hat[..., :min_len]
        waveform = waveform[..., :min_len]
        mel_hat = mel_spectrogram(
            waveform_hat,
            sample_rate=self.sample_rate,
            n_mels=self.n_mels,
        )
        mel_true = mel_spectrogram(
            waveform,
            sample_rate=self.sample_rate,
            n_mels=self.n_mels,
        )
        return torch.mean(torch.abs(mel_hat - mel_true)).item()
