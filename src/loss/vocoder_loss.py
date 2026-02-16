import torch
from torch import nn

from src.utils.spectrogram import mel_spectrogram


class STFTLoss(nn.Module):
    def __init__(self, n_fft: int, hop_length: int, win_length: int):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if y_hat.dim() == 3:
            y_hat = y_hat.squeeze(1)
        if y.dim() == 3:
            y = y.squeeze(1)

        window = torch.hann_window(self.win_length, device=y_hat.device)
        y_hat_spec = torch.stft(
            y_hat,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True,
        ).abs()
        y_spec = torch.stft(
            y,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=window,
            return_complex=True,
        ).abs()

        spectral_convergence = torch.norm(y_spec - y_hat_spec, p="fro") / (
            torch.norm(y_spec, p="fro") + 1e-8
        )
        mag_loss = torch.mean(torch.abs(torch.log(y_spec + 1e-7) - torch.log(y_hat_spec + 1e-7)))
        return spectral_convergence + mag_loss


class VocoderLoss(nn.Module):
    def __init__(
        self,
        sample_rate: int = 22050,
        n_mels: int = 80,
        waveform_weight: float = 1.0,
        mel_weight: float = 45.0,
        stft_weight: float = 2.5,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.waveform_weight = waveform_weight
        self.mel_weight = mel_weight
        self.stft_weight = stft_weight

        self.l1 = nn.L1Loss()
        self.stft_losses = nn.ModuleList(
            [
                STFTLoss(1024, 120, 600),
                STFTLoss(2048, 240, 1200),
                STFTLoss(512, 50, 240),
            ]
        )

    def forward(self, waveform_hat: torch.Tensor, waveform: torch.Tensor, **batch):
        min_len = min(waveform_hat.shape[-1], waveform.shape[-1])
        waveform_hat = waveform_hat[..., :min_len]
        waveform = waveform[..., :min_len]

        waveform_loss = self.l1(waveform_hat, waveform)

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
        mel_loss = self.l1(mel_hat, mel_true)

        stft_loss = 0.0
        for loss_fn in self.stft_losses:
            stft_loss = stft_loss + loss_fn(waveform_hat, waveform)
        stft_loss = stft_loss / len(self.stft_losses)

        total = (
            self.waveform_weight * waveform_loss
            + self.mel_weight * mel_loss
            + self.stft_weight * stft_loss
        )

        return {
            "loss": total,
            "waveform_loss": waveform_loss,
            "mel_loss": mel_loss,
            "stft_loss": stft_loss,
        }
