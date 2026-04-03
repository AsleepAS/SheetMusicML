from __future__ import annotations

import argparse
from collections import deque

import pyaudio
import torch
import torch.nn.functional as F

from audio_features import AudioFeatureExtractor
from model import SmallNoteCNN
from note_mapping import class0_to_note


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live piano note inference from microphone")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--sample-rate", type=int, default=16000)
    parser.add_argument("--clip-duration", type=float, default=1.0)
    parser.add_argument("--chunk-size", type=int, default=1024, help="Frames per audio read")
    parser.add_argument("--silence-threshold", type=float, default=0.01)
    parser.add_argument("--confidence-threshold", type=float, default=0.50)
    return parser.parse_args()


def load_model(checkpoint_path: str, device: torch.device) -> tuple[SmallNoteCNN, dict]:
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = SmallNoteCNN(num_classes=88).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, ckpt = load_model(args.checkpoint, device)
    model_sample_rate = int(ckpt.get("sample_rate", args.sample_rate))
    model_clip_duration = float(ckpt.get("clip_duration", args.clip_duration))

    if model_sample_rate != args.sample_rate:
        print(
            f"Warning: checkpoint sample_rate={model_sample_rate} but --sample-rate={args.sample_rate}. "
            f"Using {model_sample_rate} to match training."
        )

    feature_extractor = AudioFeatureExtractor(
        sample_rate=model_sample_rate,
        clip_duration=model_clip_duration,
        silence_rms_threshold=args.silence_threshold,
    )

    clip_samples = feature_extractor.clip_samples
    ring_buffer: deque[float] = deque(maxlen=clip_samples)

    pa = pyaudio.PyAudio()
    stream = pa.open(
        format=pyaudio.paInt16,
        channels=1,
        rate=model_sample_rate,
        input=True,
        frames_per_buffer=args.chunk_size,
    )

    print("Listening... Press Ctrl+C to stop.")
    last_note = None

    try:
        while True:
            data = stream.read(args.chunk_size, exception_on_overflow=False)
            chunk = feature_extractor.numpy_int16_to_waveform(data)
            ring_buffer.extend(chunk.tolist())

            if len(ring_buffer) < clip_samples:
                continue

            waveform = torch.tensor(list(ring_buffer), dtype=torch.float32)

            if feature_extractor.is_silent(waveform):
                continue

            feature = feature_extractor.waveform_to_feature(waveform).unsqueeze(0).to(device)

            with torch.no_grad():
                logits = model(feature)
                probs = F.softmax(logits, dim=1)
                conf, pred_idx = torch.max(probs, dim=1)

            confidence = conf.item()
            class_idx = pred_idx.item()
            note = class0_to_note(class_idx)

            if confidence < args.confidence_threshold:
                continue

            if note != last_note:
                print(f"{note}  (confidence={confidence:.2f})")
                last_note = note

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        stream.stop_stream()
        stream.close()
        pa.terminate()


if __name__ == "__main__":
    main()
