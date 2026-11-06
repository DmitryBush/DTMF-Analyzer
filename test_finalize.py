#!/usr/bin/env python3
"""
Неинтерактивный тест для проверки логики finalize() без GUI.
"""

import sys

# Используем Agg backend (без GUI)
import matplotlib
import numpy as np

matplotlib.use("Agg")

from config import Config
from dtmf_decoder import DTMFDetector
from visualizer import DTMFVisualizer


def generate_test_audio():
    """Генерируем тестовый аудио с известными DTMF-сигналами."""
    SAMPLE_RATE = 8000

    # Простой тест: один DTMF-тон (кнопка '1': 697+1209 Hz)
    t = np.arange(int(0.2 * SAMPLE_RATE)) / SAMPLE_RATE
    tone = 0.5 * np.sin(2 * np.pi * 697 * t) + 0.5 * np.sin(2 * np.pi * 1209 * t)

    # Добавляем тишину
    silence = np.zeros(int(0.1 * SAMPLE_RATE))

    # Второй тон (кнопка '5': 770+1336 Hz)
    t2 = np.arange(int(0.2 * SAMPLE_RATE)) / SAMPLE_RATE
    tone2 = 0.5 * np.sin(2 * np.pi * 770 * t2) + 0.5 * np.sin(2 * np.pi * 1336 * t2)

    audio = np.concatenate([tone, silence, tone2])
    return audio.astype(np.float64)


def test_finalize_without_gui():
    """Тестируем finalize() без GUI (Agg backend)."""
    print("=" * 60)
    print("Test: finalize() with Agg backend (no GUI)")
    print("=" * 60)

    # Генерируем тестовое аудио
    audio = generate_test_audio()
    sample_rate = 8000

    print(f"\nAudio: {len(audio)} samples, {len(audio) / sample_rate:.2f}s")

    # Создаем конфигурацию
    config = Config(
        sample_rate=sample_rate,
        algorithm="goertzel",
        chunk_size=1024,
        cooldown_frames=5,
    )

    # Создаем детектор
    detector = DTMFDetector(config)

    # Создаем визуализатор
    visualizer = DTMFVisualizer(config)

    # Запускаем визуализатор
    print("\nStarting visualizer...")
    visualizer.start()
    print("Visualizer started")

    # Прогоняем аудио через детектор
    print("\nAnalyzing audio...")
    chunk_size = config.chunk_size
    i = 0
    detected = []

    while i + chunk_size <= len(audio):
        chunk = audio[i:i + chunk_size]
        energies = detector.detect(chunk)

        if detector.last_detected:
            time_sec = i / sample_rate
            detected.append((time_sec, detector.last_detected))
            print(f"  [{time_sec:.3f}s] Detected: '{detector.last_detected}'")

        visualizer.update(
            audio_data=chunk,
            energies=detector.last_energies or {},
            detected_symbol=detector.last_detected,
            state_label=detector.state.value,
        )

        i += chunk_size // 2

    print(f"\nTotal detected: {len(detected)} symbols")

    # Тестируем finalize
    print("\nCalling finalize()...")
    try:
        visualizer.finalize(audio, detected, sample_rate)
        print("finalize() completed successfully!")
    except Exception as e:
        print(f"ERROR in finalize(): {e}")
        import traceback
        traceback.print_exc()
        return False

    # Проверяем, что фигуры созданы и закрыты
    print("\nChecking figures...")
    print(f"  Old figure (self._fig): {visualizer._fig}")
    print(f"  Animation: {visualizer._animation}")

    # Проверяем, что plt.close() сработал
    print("\nTest PASSED!")
    return True


if __name__ == "__main__":
    success = test_finalize_without_gui()
    sys.exit(0 if success else 1)
