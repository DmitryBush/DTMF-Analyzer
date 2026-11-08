#!/usr/bin/env python3
"""
Генерация тестового WAV-файла с DTMF-сигналами для проверки визуализации.

Запуск: python tests/fixtures/dtmf_generator.py
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

# Добавляем корень проекта в путь для импорта Config (если нужен)
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Частоты DTMF
ROW_FREQS = [697, 770, 852, 941]
COL_FREQS = [1209, 1336, 1477, 1633]
DTMF_KEYS = [
    ['1', '2', '3', 'A'],
    ['4', '5', '6', 'B'],
    ['7', '8', '9', 'C'],
    ['*', '0', '#', 'D'],
]

SAMPLE_RATE = 8000
DURATION_PER_TONE = 0.15  # 150ms per tone
SILENCE_DURATION = 0.05  # 50ms silence between tones


def generate_dtmf_tone(key: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Генерировать один DTMF-тон."""
    row = None
    col = None
    for i, r in enumerate(DTMF_KEYS):
        for j, k in enumerate(r):
            if k == key:
                row = i
                col = j
                break
        if row is not None:
            break

    if row is None or col is None:
        raise ValueError(f"Unknown key: {key}")

    f1 = ROW_FREQS[row]
    f2 = COL_FREQS[col]

    t = np.arange(int(DURATION_PER_TONE * sample_rate)) / sample_rate
    tone = 0.5 * np.sin(2 * np.pi * f1 * t) + 0.5 * np.sin(2 * np.pi * f2 * t)

    return tone


def generate_dtmf_sequence(sequence: str, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Генерировать массив с последовательностью DTMF-сигналов."""
    samples = []

    for i, key in enumerate(sequence):
        tone = generate_dtmf_tone(key, sample_rate)
        samples.append(tone)

        if i < len(sequence) - 1:
            silence = np.zeros(int(SILENCE_DURATION * sample_rate))
            samples.append(silence)

    audio = np.concatenate(samples)
    return audio


if __name__ == "__main__":
    sequence = "123*456#789A0B#"
    audio = generate_dtmf_sequence(sequence)

    output_path = "test_dtmf.wav"
    sf.write(output_path, audio, SAMPLE_RATE, subtype='PCM_16')

    duration = len(audio) / SAMPLE_RATE
    print(f"Generated: {output_path}")
    print(f"  Duration: {duration:.2f}s")
    print(f"  Samples: {len(audio)}")
    print(f"  Sample rate: {SAMPLE_RATE} Hz")
    print(f"  Sequence: {sequence}")
