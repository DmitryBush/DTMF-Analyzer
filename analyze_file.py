#!/usr/bin/env python3
"""
Скрипт для анализа WAV-файла на наличие DTMF-сигналов.

Загружает WAV файл, последовательно анализирует его чанками
и выводит распознанные символы + интерактивный график.

Использование:
    python analyze_file.py <path_to_wav> [--algorithm goertzel|fft]
                             [--chunk-size 512|1024|2048|4096]
                             [--pause 0.5]
                             [--log-level INFO|DEBUG|WARNING]

Поддерживаемые форматы: WAV (PCM 16-bit, 32-bit float).
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import time
from typing import List, Optional, Tuple

import numpy as np

from config import Config
from dtmf_decoder import DTMFDetector
from visualizer import DTMFVisualizer

logger: logging.Logger = logging.getLogger("dtmf.analyze_file")

# ---------------------------------------------------------------------------
# Кнопка прерывания
# ---------------------------------------------------------------------------
_stop_requested: bool = False


def _signal_handler(signum: int, frame) -> None:
    """Обработчик SIGINT / Ctrl+C."""
    global _stop_requested
    _stop_requested = True
    logger.info("Interrupt received, finalizing...")


# ---------------------------------------------------------------------------
# Загрузка WAV-файла
# ---------------------------------------------------------------------------
def load_wav(filepath: str) -> Tuple[np.ndarray, int]:
    """
    Загрузить WAV-файл с помощью soundfile.

    Args:
        filepath: Путь к WAV-файлу.

    Returns:
        Кортеж (data, sample_rate), где data — моно-сигнал float64.

    Raises:
        FileNotFoundError: Если файл не найден.
        ValueError: Если файл не является поддерживаемым WAV.
    """
    import soundfile as sf

    if not filepath:
        raise ValueError("Path to WAV file is empty.")

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"WAV file not found: {filepath}")

    logger.info("Loading WAV file: %s", filepath)
    data, sample_rate = sf.read(filepath, dtype="float32", always_2d=False)

    if data.ndim == 0:
        raise ValueError(f"Empty audio data in: {filepath}")

    if data.ndim > 1:
        # Стерео / многоканальный → моно (среднее каналов)
        logger.warning(
            "Multi-channel audio (%d channels). Converting to mono (average).",
            data.shape[1],
        )
        data = data.mean(axis=1)

    # Конвертация в float64 для обработки
    data = data.astype(np.float64)

    logger.info(
        "Loaded: duration=%.3fs, frames=%d, sample_rate=%d, dtype=%s",
        len(data) / sample_rate,
        len(data),
        sample_rate,
        data.dtype,
    )

    if sample_rate not in (8000, 16000):
        logger.warning(
            "Unusual sample rate: %d Hz. Goertzel is adaptive, so it should work.",
            sample_rate,
        )

    return data, sample_rate


# ---------------------------------------------------------------------------
# Анализ чанками
# ---------------------------------------------------------------------------
def analyze_chunked(
        data: np.ndarray,
        sample_rate: int,
        detector: DTMFDetector,
        visualizer: DTMFVisualizer,
        chunk_size: int = 1024,
        step: int = 512,
        pause: float = 0.5,
) -> List[Tuple[float, str]]:
    """
    Последовательно прогнать аудио-данные чанками и детектировать DTMF.

    Args:
        data: Моно-сигнал float64.
        sample_rate: Частота дискретизации.
        detector: Экземпляр DTMFDetector.
        visualizer: Экземпляр DTMFVisualizer.
        chunk_size: Размер чанка (сэмплов).
        step: Шаг между чанками (overlap = chunk_size - step).
        pause: Пауза после обнаружения символа (секунды).

    Returns:
        Список кортежей (позиция_в_секундах, символ).
    """
    detected: List[Tuple[float, str]] = []
    total_frames: int = len(data)
    i: int = 0

    logger.info(
        "Analyzing: %d frames, chunk=%d, step=%d, total_chunks=%d",
        total_frames,
        chunk_size,
        step,
        (total_frames - chunk_size) // step + 1,
    )

    while i + chunk_size <= total_frames:
        if _stop_requested:
            logger.info("Stop requested at frame %d", i)
            break

        chunk = data[i: i + chunk_size]
        energies = detector.detect(chunk)

        if energies is not None:
            # energies — это возвращаемое значение detect(), но нам нужно
            # получить символ из detector.last_detected
            symbol = detector.last_detected
            if symbol:
                time_sec = i / sample_rate
                detected.append((time_sec, symbol))
                logger.info(
                    "[%08.3fs] Detected: '%s'",
                    time_sec,
                    symbol,
                )
                # Пауза после обнаружения символа
                time.sleep(pause)

        # Обновляем визуализатор (последний чанк + энергии)
        last_energies = detector.last_energies
        visualizer.update(
            audio_data=chunk,
            energies=last_energies,
            detected_symbol=detector.last_detected,
            state_label=detector.state.value,
        )

        i += step

    logger.info(
        "Analysis complete: %d symbols detected in %d frames",
        len(detected),
        i,
    )

    return detected


# ---------------------------------------------------------------------------
# Финализация
# ---------------------------------------------------------------------------
def finalize(
        data: np.ndarray,
        sample_rate: int,
        visualizer: DTMFVisualizer,
        detected: List[Tuple[float, str]],
) -> None:
    """
    Показать финальный график с осциллограммой всего файла и маркерами.

    Args:
        data: Полный моно-сигнал float64.
        sample_rate: Частота дискретизации.
        visualizer: Экземпляр DTMFVisualizer.
        detected: Список обнаруженных символов (позиция_в_секундах, символ).
    """
    visualizer.finalize(data, detected, sample_rate)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """
    Парсинг командной строки.

    Args:
        argv: Список аргументов (по умолчанию sys.argv[1:]).

    Returns:
        Объект Namespace с распарсенными аргументами.
    """
    parser = argparse.ArgumentParser(
        description="Анализ DTMF-сигналов из WAV-файла",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python analyze_file.py dtmf_recording.wav\n"
            "  python analyze_file.py dtmf.wav --algorithm fft --chunk-size 2048\n"
            "  python analyze_file.py dtmf.wav --pause 1.0 --log-level DEBUG\n"
        ),
    )

    parser.add_argument(
        "filepath",
        type=str,
        help="Путь к WAV-файлу",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        choices=["goertzel", "fft"],
        default="goertzel",
        help="Алгоритм детектирования (default: goertzel)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        choices=[512, 1024, 2048, 4096],
        default=1024,
        help="Размер чанка в сэмплах (default: 1024)",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=256,
        help="Шаг между чанками в сэмплах (default: 256, overlap=768 для chunk=1024)",
    )
    parser.add_argument(
        "--cooldown",
        type=int,
        default=5,
        help="Кол-во чанков игнорирования после обнаружения (default: 5)",
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=0.5,
        help="Пауза после обнаружения символа, секунды (default: 0.5)",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Уровень логирования (default: INFO)",
    )

    return parser.parse_args(argv)


# ---------------------------------------------------------------------------
# Основная функция
# ---------------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> int:
    """
    Точка входа для анализа DTMF из WAV-файла.

    Args:
        argv: Список аргументов командной строки.

    Returns:
        Код выхода: 0 — успех, 1 — ошибка.
    """
    args = parse_args(argv)

    # Настройка логирования
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    # Регистрация обработчика Ctrl+C
    signal.signal(signal.SIGINT, _signal_handler)

    # Загрузка файла
    try:
        data, sample_rate = load_wav(args.filepath)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    # Создание конфигурации
    config = Config(
        sample_rate=sample_rate,
        algorithm=args.algorithm,
        chunk_size=args.chunk_size,
        cooldown_frames=args.cooldown,
    )

    # Создание детектора
    detector = DTMFDetector(config)

    # Создание визуализатора
    visualizer = DTMFVisualizer(config)

    # Запуск визуализатора
    visualizer.start()

    try:
        # Анализ чанками
        detected = analyze_chunked(
            data=data,
            sample_rate=sample_rate,
            detector=detector,
            visualizer=visualizer,
            chunk_size=args.chunk_size,
            step=args.step,
            pause=args.pause,
        )

        # Финализация
        if detected:
            print("\n" + "=" * 50)
            print("DETECTED DTMF SYMBOLS:")
            print("=" * 50)
            for time_sec, symbol in detected:
                print(f"  [{time_sec:08.3f}s] '{symbol}'")
            print("=" * 50)
        else:
            print("\nNo DTMF symbols detected.")

        # Показать финальный график
        finalize(data, sample_rate, visualizer, detected)

    except Exception as exc:
        logger.error("Error during analysis: %s", exc, exc_info=True)
        return 1
    finally:
        visualizer.stop()

    return 0


if __name__ == "__main__":
    sys.exit(main())
