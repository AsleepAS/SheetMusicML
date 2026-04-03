"""Simple DSP preprocessing and log-mel feature extraction."""

from __future__ import annotations

import numpy as np
import torch
import torchaudio


class AudioFeatureExtractor:
    """Shared feature pipeline for training and live inference."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_fft: int = 1024,
        hop_length: int = 256,
        n_mels: int = 64,
        clip_duration: float = 1.0,
        silence_rms_threshold: float = 0.01,
    ) -> None:
        self.sample_rate = sample_rate
        self.clip_samples = int(sample_rate * clip_duration)
        self.silence_rms_threshold = silence_rms_threshold

        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            n_mels=n_mels,
            power=2.0,
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)

    def _fix_length(self, waveform: torch.Tensor) -> torch.Tensor:
        """Pad or trim waveform to the configured fixed clip length."""
        n = waveform.numel()
        if n == self.clip_samples:
            return waveform
        if n > self.clip_samples:
            return waveform[: self.clip_samples]
        pad = self.clip_samples - n
        return torch.nn.functional.pad(waveform, (0, pad))

    @staticmethod
    def normalize_waveform(waveform: torch.Tensor) -> torch.Tensor:
        """Peak normalize waveform to roughly [-1, 1]."""
        peak = waveform.abs().max()
        if peak > 0:
            waveform = waveform / peak
        return waveform

    def rms(self, waveform: torch.Tensor) -> float:
        return torch.sqrt(torch.mean(waveform**2)).item()

    def is_silent(self, waveform: torch.Tensor) -> bool:
        return self.rms(waveform) < self.silence_rms_threshold

    def waveform_to_feature(self, waveform: torch.Tensor) -> torch.Tensor:
        """Convert 1D waveform tensor to [1, n_mels, time] log-mel feature."""
        waveform = waveform.float().flatten()
        waveform = self._fix_length(waveform)
        waveform = self.normalize_waveform(waveform)

        mel = self.mel_spec(waveform)
        log_mel = self.amplitude_to_db(mel)

        # Normalize per-sample feature for stable optimization/inference.
        mean = log_mel.mean()
        std = log_mel.std().clamp_min(1e-6)
        log_mel = (log_mel - mean) / std

        return log_mel.unsqueeze(0)  # [1, n_mels, time]

    def numpy_int16_to_waveform(self, data: bytes) -> torch.Tensor:
        """Convert raw int16 PCM bytes from PyAudio to float waveform."""
        audio = np.frombuffer(data, dtype=np.int16).astype(np.float32)
        audio = audio / 32768.0
        return torch.from_numpy(audio)
