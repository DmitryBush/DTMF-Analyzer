"""
Источник аудио из WAV-файла.

Имитирует интерфейс AudioCapture (start/stop/get_chunk/get_stats),
чтобы полностью переиспользовать пайплайн анализа DTMF.

Особенности:
- Автоматическое приведение к моно float64
- realtime_factor: 1.0 = реальное время, 0 = макс. скорость
- step < chunk_size — перекрытие окон (для коротких тонов)
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional, Tuple

import numpy as np

from config import Config

logger: logging.Logger = logging.getLogger("dtmf.file_source")


# ---------------------------------------------------------------------------
# Утилиты загрузки WAV
# ---------------------------------------------------------------------------
def get_wav_sample_rate(filepath: str) -> int:
    """Прочитать sample rate из WAV, не загружая данные."""
    import soundfile as sf

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"WAV file not found: {filepath}")
    try:
        return int(sf.info(filepath).samplerate)
    except Exception as exc:
        raise ValueError(f"Cannot read WAV file {filepath}: {exc}") from exc


def load_wav(filepath: str) -> Tuple[np.ndarray, int]:
    """Загрузить WAV как моно float64."""
    import soundfile as sf

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"WAV file not found: {filepath}")
    try:
        data, sr = sf.read(filepath, dtype="float32", always_2d=False)
    except Exception as exc:
        raise ValueError(f"Cannot read WAV file {filepath}: {exc}") from exc

    if data.ndim == 0 or len(data) == 0:
        raise ValueError(f"Empty audio data in: {filepath}")

    if data.ndim > 1:
        logger.warning(
            "Multi-channel audio (%d channels). Converting to mono (average).",
            data.shape[1],
        )
        data = data.mean(axis=1)

    return data.astype(np.float64), int(sr)


# ---------------------------------------------------------------------------
# FileSource
# ---------------------------------------------------------------------------
class FileSource:
    """
    Источник чанков из WAV-файла (совместим с AudioCapture).

    Пример:
        >>> config = Config(sample_rate=8000, chunk_size=1024)
        >>> src = FileSource("dtmf.wav", config, realtime_factor=1.0)
        >>> src.start()
        >>> while (chunk := src.get_chunk()) is not None:
        ...     process(chunk)
        >>> src.stop()
    """

    def __init__(
        self,
        filepath: str,
        config: Config,
        realtime_factor: float = 1.0,
        step: Optional[int] = None,
    ) -> None:
        self._config = config
        self._realtime_factor = realtime_factor
        self._data, self._sample_rate = load_wav(filepath)
        self._chunk_size = config.chunk_size
        # По умолчанию перекрытие 50% (chunk_size // 2), чтобы не пропускать тоны на стыках
        self._step = step if step is not None else max(1, config.chunk_size // 2)
        self._pos = 0
        self._running = False
        self._start_time = 0.0
        self._frame_count = 0

        if self._sample_rate != config.sample_rate:
            logger.warning(
                "File sample rate (%d Hz) != Config sample rate (%d Hz). "
                "DTMF frequencies will be mis-analyzed!",
                self._sample_rate,
                config.sample_rate,
            )

        logger.info(
            "FileSource: %s | %.2fs @ %d Hz | chunk=%d step=%d | realtime_factor=%.2f",
            filepath,
            len(self._data) / self._sample_rate if self._sample_rate else 0.0,
            self._sample_rate,
            self._chunk_size,
            self._step,
            realtime_factor,
        )

    # ------------------------------------------------------------------
    # Свойства
    # ------------------------------------------------------------------
    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def duration_seconds(self) -> float:
        return len(self._data) / self._sample_rate if self._sample_rate else 0.0

    @property
    def audio_data(self) -> np.ndarray:
        """Полный сигнал — нужен для finalize()."""
        return self._data

    @property
    def progress(self) -> float:
        if len(self._data) == 0:
            return 1.0
        return min(1.0, self._pos / len(self._data))

    @property
    def is_exhausted(self) -> bool:
        return self._pos + self._chunk_size > len(self._data)

    # ------------------------------------------------------------------
    # Жизненный цикл
    # ------------------------------------------------------------------
    def start(self) -> None:
        self._pos = 0
        self._frame_count = 0
        self._start_time = time.perf_counter()
        self._running = True
        logger.info("FileSource started")

    def stop(self) -> None:
        if self._running:
            logger.info("FileSource stopped at %.1f%%", self.progress * 100)
        self._running = False

    # ------------------------------------------------------------------
    # Данные
    # ------------------------------------------------------------------
    def get_chunk(self) -> Optional[np.ndarray]:
        if not self._running:
            return None
        if self._pos + self._chunk_size > len(self._data):
            return None  # EOF

        chunk = self._data[self._pos:self._pos + self._chunk_size].copy()
        self._pos += self._step
        self._frame_count += 1

        # Pacing (по реальному времени на основе потреблённых сэмплов)
        if self._realtime_factor > 0:
            expected = (self._pos / self._sample_rate) / self._realtime_factor
            elapsed = time.perf_counter() - self._start_time
            sleep_t = expected - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)

        return chunk

    def get_stats(self) -> dict:
        elapsed = time.perf_counter() - self._start_time if self._start_time else 0.0
        return {
            "running": self._running,
            "frames": self._frame_count,
            "xruns": 0,
            "buffer_size": 0,
            "history_size": 0,
            "elapsed_seconds": elapsed,
            "fps": self._frame_count / elapsed if elapsed > 0 else 0.0,
            "progress": self.progress,
        }