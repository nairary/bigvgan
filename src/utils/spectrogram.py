import math

import torch


def _hz_to_mel(freq_hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + freq_hz / 700.0)


def _mel_to_hz(mels: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mels / 2595.0) - 1.0)


def create_mel_filterbank(
    sample_rate: int,
    n_fft: int,
    n_mels: int,
    f_min: float,
    f_max: float,
    device: torch.device,
) -> torch.Tensor:
    n_freqs = n_fft // 2 + 1
    mels = torch.linspace(
        _hz_to_mel(torch.tensor(f_min)),
        _hz_to_mel(torch.tensor(f_max)),
        n_mels + 2,
        device=device,
    )
    hz = _mel_to_hz(mels)
    bins = torch.floor((n_fft + 1) * hz / sample_rate).long()

    fb = torch.zeros(n_mels, n_freqs, device=device)
    for i in range(1, n_mels + 1):
        left = bins[i - 1].item()
        center = bins[i].item()
        right = bins[i + 1].item()

        if center == left:
            center += 1
        if right == center:
            right += 1

        for j in range(left, center):
            if 0 <= j < n_freqs:
                fb[i - 1, j] = (j - left) / max(center - left, 1)
        for j in range(center, right):
            if 0 <= j < n_freqs:
                fb[i - 1, j] = (right - j) / max(right - center, 1)

    return fb


def mel_spectrogram(
    waveform: torch.Tensor,
    sample_rate: int = 22050,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: float | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    if waveform.dim() == 3:
        waveform = waveform.squeeze(1)

    if f_max is None:
        f_max = sample_rate / 2

    window = torch.hann_window(win_length, device=waveform.device)
    stft = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        return_complex=True,
    )
    magnitude = stft.abs()
    mel_fb = create_mel_filterbank(
        sample_rate=sample_rate,
        n_fft=n_fft,
        n_mels=n_mels,
        f_min=f_min,
        f_max=f_max,
        device=waveform.device,
    )
    mel = torch.matmul(mel_fb.unsqueeze(0), magnitude)
    return torch.log(torch.clamp(mel, min=eps))


def length_to_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    if max_len is None:
        max_len = int(lengths.max().item())
    idx = torch.arange(max_len, device=lengths.device)
    return idx.unsqueeze(0) < lengths.unsqueeze(1)
