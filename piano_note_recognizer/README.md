# Piano Note Recognizer (MVP)

A simple, script-first PyTorch project for **live single-note piano recognition**.

It listens to microphone audio with **PyAudio**, extracts **log-mel spectrogram** features, and runs a small CNN to classify one of **88 piano keys**.

## Current scope (v1)

- Piano only
- Single note only
- Near-real-time note prediction in terminal
- No chords
- No timing / durations
- No sheet music
- No MIDI export

## Why this design

- **DSP + ML hybrid**: fixed log-mel features are easy to inspect and debug.
- **Small CNN**: enough capacity for a baseline note classifier without complexity.
- **Single feature path**: same preprocessing in training and live inference.

## 88-key mapping

This project uses the standard 88-key piano range:

- Lowest key: **A0**
- Highest key: **C8**

User-facing classes are documented as:

- `class 1 -> A0`
- `class 88 -> C8`

Internally, PyTorch uses zero-based labels (`0..87`).

See `note_mapping.py` for exact mappings.

## Setup

```bash
cd piano_note_recognizer
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> Note: `PyAudio` may need system audio dependencies (PortAudio). Install PortAudio first if `pip install pyaudio` fails.

## Dataset expectations

Use isolated piano-note audio clips organized by note folder name:

```text
data/
  A0/
    001.wav
    002.wav
  A#0/
    001.wav
  B0/
    ...
  ...
  C8/
    001.wav
```

Rules:

- Folder names must match note names exactly (sharp names only): `A0 ... C8`
- Each file should contain one isolated piano note
- Supported extensions: wav, flac, mp3, ogg, m4a

A practical public source for isolated piano notes is the **NSynth** dataset (filter to acoustic piano, then export clips into the folder layout above).

## Train

Example:

```bash
python train.py \
  --data-dir ../data/piano_notes \
  --epochs 20 \
  --batch-size 32 \
  --checkpoint-path checkpoints/best_model.pt
```

Training behavior:

- Random train/validation split
- Cross-entropy loss
- Adam optimizer
- Saves best checkpoint by validation accuracy

## Live inference

After training:

```bash
python infer_live.py \
  --checkpoint checkpoints/best_model.pt \
  --sample-rate 16000 \
  --chunk-size 1024 \
  --confidence-threshold 0.50
```

Behavior:

- Opens microphone stream with PyAudio
- Uses sliding audio window (~1 second by default)
- Skips silent windows
- Predicts one note out of 88
- Prints note only when prediction changes (reduces spam)

Example output:

```text
C4  (confidence=0.78)
G4  (confidence=0.81)
```

## Known limitations

- Works best with clean, isolated piano notes
- Assumes single-note input (no chords)
- Real-time predictions are approximate
- Microphone quality, room noise, and latency matter
- Domain shift (different piano/timbre/recording setup) can reduce accuracy

## Project files

```text
piano_note_recognizer/
  README.md
  requirements.txt
  note_mapping.py
  audio_features.py
  model.py
  dataset.py
  train.py
  infer_live.py
  checkpoints/
```
