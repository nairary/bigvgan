from pathlib import Path

import torchaudio
from torch.utils.data import Dataset

from src.utils.spectrogram import mel_spectrogram


class CustomDirDataset(Dataset):
    """Dataset for directories with audio and transcriptions subfolders."""

    def __init__(
        self,
        data_dir: str,
        sample_rate: int = 22050,
        n_mels: int = 80,
        n_fft: int = 1024,
        hop_length: int = 256,
        win_length: int = 1024,
        f_min: float = 0.0,
        f_max: float | None = None,
        limit: int | None = None,
    ):
        self.data_dir = Path(data_dir)
        self.audio_dir = self.data_dir / "audio"
        self.transcriptions_dir = self.data_dir / "transcriptions"

        self.sample_rate = sample_rate
        self.n_mels = n_mels
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.f_min = f_min
        self.f_max = f_max

        if not self.audio_dir.exists():
            raise FileNotFoundError(f"Audio dir was not found: {self.audio_dir}")

        self.audio_paths = sorted(self.audio_dir.glob("*.wav"))
        if limit is not None:
            self.audio_paths = self.audio_paths[:limit]

        if len(self.audio_paths) == 0:
            raise ValueError(f"No .wav files found in {self.audio_dir}")

    def __len__(self) -> int:
        return len(self.audio_paths)

    def __getitem__(self, idx: int) -> dict:
        audio_path = self.audio_paths[idx]
        utt_id = audio_path.stem

        waveform, sr = torchaudio.load(audio_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        if sr != self.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sr,
                new_freq=self.sample_rate,
            )

        melspec = mel_spectrogram(
            waveform,
            sample_rate=self.sample_rate,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mels=self.n_mels,
            f_min=self.f_min,
            f_max=self.f_max,
        )

        item = {
            "utt_id": utt_id,
            "audio_path": str(audio_path),
            "waveform": waveform,
            "waveform_length": waveform.shape[-1],
            "melspec": melspec.squeeze(0),
            "melspec_length": melspec.shape[-1],
        }

        text_path = self.transcriptions_dir / f"{utt_id}.txt"
        if text_path.exists():
            item["transcription"] = text_path.read_text(encoding="utf-8").strip()

        return item
