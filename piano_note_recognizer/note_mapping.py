"""Mapping utilities for 88-key piano notes.

User-facing classes are 1..88:
  class 1  -> A0
  class 88 -> C8

Internally for PyTorch we use 0-based indices 0..87.
"""

from __future__ import annotations

from typing import List

NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _build_piano_notes() -> List[str]:
    """Build the ordered 88-key piano note list from A0 to C8."""
    notes: List[str] = []
    midi_start = 21  # A0
    midi_end = 108  # C8
    for midi in range(midi_start, midi_end + 1):
        name = NOTE_NAMES_SHARP[midi % 12]
        octave = (midi // 12) - 1
        notes.append(f"{name}{octave}")
    return notes


PIANO_NOTES: List[str] = _build_piano_notes()  # length 88

# User-facing classes: 1..88
CLASS_TO_NOTE = {cls: PIANO_NOTES[cls - 1] for cls in range(1, 89)}
NOTE_TO_CLASS = {note: cls for cls, note in CLASS_TO_NOTE.items()}


def class1_to_note(class_id: int) -> str:
    """Convert user-facing class id (1..88) to note name."""
    if class_id < 1 or class_id > 88:
        raise ValueError(f"class_id must be in 1..88, got {class_id}")
    return CLASS_TO_NOTE[class_id]


def class0_to_note(class_idx: int) -> str:
    """Convert 0-based class index (0..87) to note name."""
    if class_idx < 0 or class_idx > 87:
        raise ValueError(f"class_idx must be in 0..87, got {class_idx}")
    return PIANO_NOTES[class_idx]


def note_to_class0(note: str) -> int:
    """Convert note name (e.g., C4) to 0-based class index."""
    class1 = NOTE_TO_CLASS.get(note)
    if class1 is None:
        raise ValueError(f"Unknown note name: {note}")
    return class1 - 1


if __name__ == "__main__":
    print("First key:", class1_to_note(1))
    print("Last key:", class1_to_note(88))
    print("Total keys:", len(PIANO_NOTES))
