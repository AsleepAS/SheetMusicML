"""Dataset loader for isolated piano note audio clips.

Expected layout:

DATASET_ROOT/
  A0/
    sample1.wav
    sample2.wav
  A#0/
    ...
  ...
  C8/
    ...
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import torch
import torchaudio
from torch.utils.data import Dataset

from audio_features import AudioFeatureExtractor
from note_mapping import PIANO_NOTES, note_to_class0

AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


class PianoNoteDataset(Dataset):
    def __init__(self, root_dir: str, feature_extractor: AudioFeatureExtractor) -> None:
        self.root_dir = Path(root_dir)
        self.feature_extractor = feature_extractor
        self.samples: List[Tuple[Path, int]] = self._scan_samples()

        if not self.samples:
            raise RuntimeError(f"No audio samples found under {self.root_dir}")

    def _scan_samples(self) -> List[Tuple[Path, int]]:
        samples: List[Tuple[Path, int]] = []
        for note in PIANO_NOTES:
            note_dir = self.root_dir / note
            if not note_dir.exists():
                continue
            class_idx = note_to_class0(note)
            for path in note_dir.iterdir():
                if path.suffix.lower() in AUDIO_EXTENSIONS and path.is_file():
                    samples.append((path, class_idx))
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        path, target = self.samples[idx]
        waveform, sample_rate = torchaudio.load(path)

        # Convert multi-channel to mono by averaging channels.
        waveform = waveform.mean(dim=0)

        if sample_rate != self.feature_extractor.sample_rate:
            waveform = torchaudio.functional.resample(
                waveform,
                orig_freq=sample_rate,
                new_freq=self.feature_extractor.sample_rate,
            )

        feature = self.feature_extractor.waveform_to_feature(waveform)
        target_tensor = torch.tensor(target, dtype=torch.long)
        return feature, target_tensor
