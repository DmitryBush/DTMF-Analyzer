"""
Модуль захвата аудио с микрофона.
Использует sounddevice.InputStream в callback-режиме.
Данные поступают в потокобезопасную очередь (queue.Queue).
Каждый чанк обрабатывается ровно один раз.
"""
from __future__ import annotations

import logging
import platform
import queue
import threading
import time
from collections import deque
from typing import Optional

import numpy as np
import sounddevice as sd

from config import Config

logger: logging.Logger = logging.getLogger("dtmf.audio_capture")

# ---------------------------------------------------------------------------
# Кроссплатформенный приоритет host API
# ---------------------------------------------------------------------------
_SYSTEM = platform.system()

if _SYSTEM == "Windows":
    _HOST_API_PRIORITY: dict[str, int] = {
        "WASAPI": 100, "ASIO": 90, "DirectSound": 20, "MME": 10, "WaveIn": 5,
    }
elif _SYSTEM == "Darwin":
    _HOST_API_PRIORITY = {
        "CoreAudio": 100, "Soundflower": 50, "BlackHole": 50,
    }
else:  # Linux и прочее
    _HOST_API_PRIORITY = {
        "JACK": 100, "ALSA": 80, "PulseAudio": 70, "PipeWire": 90, "OSS": 10,
    }


class AudioCapture:
    """
    Захват аудио с микрофона в реальном времени.

    Данные поступают в queue.Queue. Потребитель забирает чанки
    через get_chunk() — каждый чанк доставляется ровно один раз.

    Пример:
        >>> config = Config()
        >>> with AudioCapture(config) as ac:
        ...     ac.start()
        ...     while True:
        ...         chunk = ac.get_chunk(timeout=0.1)
        ...         if chunk is not None:
        ...             process(chunk)
    """

    # Максимум чанков в очереди; старые отбрасываются при переполнении
    _QUEUE_MAX: int = 16

    def __init__(self, config: Config) -> None:
        self._config: Config = config
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=self._QUEUE_MAX)
        self._lock: threading.Lock = threading.Lock()
        self._stream: Optional[sd.InputStream] = None
        self._running: bool = False
        self._history: deque[np.ndarray] = deque(maxlen=64)

        # Статистика
        self._frame_count: int = 0
        self._xrun_count: int = 0
        self._drop_count: int = 0
        self._start_time: float = 0.0
        self._last_frame_time: float = 0.0

    # ------------------------------------------------------------------
    # Callback для sounddevice (вызывается из аудио-потока)
    # ------------------------------------------------------------------
    def _audio_callback(
            self,
            indata: np.ndarray,
            frames: int,
            time_info: dict,
            status: sd.CallbackFlags,
    ) -> None:
        self._frame_count += 1
        self._last_frame_time = time.perf_counter()

        if status:
            status_str = str(status).lower()
            if "overrun" in status_str or "overload" in status_str:
                self._xrun_count += 1
                if self._xrun_count <= 5 or self._xrun_count % 100 == 0:
                    logger.warning(
                        "Buffer overrun (xrun #%d, frames=%d)",
                        self._xrun_count, self._frame_count,
                    )
            if "input" in status_str and "underflow" not in status_str:
                logger.warning("Input error at frame %d: %s", self._frame_count, status)

        # Моно: первый канал
        data: np.ndarray = indata[:, 0] if indata.ndim > 1 else indata

        # Копируем и кладём в очередь (звук. буфер может переиспользоваться)
        chunk = data.copy()
        try:
            self._queue.put_nowait(chunk)
        except queue.Full:
            # Очередь переполнена — анализ не поспевает; отбрасываем старый
            self._drop_count += 1
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._queue.put_nowait(chunk)
            except queue.Full:
                pass

        # История для осциллограммы
        with self._lock:
            self._history.append(chunk)

    # ------------------------------------------------------------------
    # Публичные методы
    # ------------------------------------------------------------------
    def get_chunk(self, timeout: float = 0.05) -> Optional[np.ndarray]:
        """
        Получить следующий аудио-чанк из очереди.

        Каждый чанк возвращается ровно один раз.

        Args:
            timeout: Максимальное время ожидания (сек).

        Returns:
            Массив numpy (N,) или None если нет данных.
        """
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def get_history(self) -> np.ndarray:
        """Объединённая история для осциллограммы."""
        with self._lock:
            if not self._history:
                return np.array([], dtype=np.float64)
            return np.concatenate(list(self._history), axis=0)

    def get_stats(self) -> dict:
        elapsed = time.perf_counter() - self._start_time if self._start_time else 0.0
        return {
            "running": self._running,
            "frames": self._frame_count,
            "xruns": self._xrun_count,
            "drops": self._drop_count,
            "queue_size": self._queue.qsize(),
            "history_size": len(self._history),
            "elapsed_seconds": elapsed,
            "fps": self._frame_count / elapsed if elapsed > 0 else 0.0,
        }

    # ------------------------------------------------------------------
    # Утилиты для устройств (кроссплатформенные)
    # ------------------------------------------------------------------
    @staticmethod
    def _get_device_host_api(device_index: int) -> str:
        try:
            for api in sd.query_hostapis():
                if device_index in api.get("devices", []):
                    return api.get("name", "Unknown")
        except Exception:
            pass
        return "Unknown"

    @staticmethod
    def _get_input_candidates() -> list[tuple[int, dict]]:
        all_devices = sd.query_devices()
        return [
            (i, dev) for i, dev in enumerate(all_devices)
            if dev["max_input_channels"] > 0
        ]

    @staticmethod
    def _deduplicate_devices(candidates: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
        seen: dict[str, list[tuple[int, dict]]] = {}
        for idx, dev in candidates:
            name_key = dev["name"].strip().lower()
            seen.setdefault(name_key, []).append((idx, dev))

        result: list[tuple[int, dict]] = []
        for name_key, variants in seen.items():
            if len(variants) == 1:
                result.append(variants[0])
            else:
                def _api_priority(item: tuple[int, dict]) -> int:
                    api_name = AudioCapture._get_device_host_api(item[0])
                    return _HOST_API_PRIORITY.get(api_name, 0)
                variants.sort(key=_api_priority, reverse=True)
                result.append(variants[0])
        return result

    @staticmethod
    def _sort_devices(devices: list[tuple[int, dict]]) -> list[tuple[int, dict]]:
        try:
            default_dev = sd.default.device
            default_input_idx = default_dev[0] if default_dev else -1
        except Exception:
            default_input_idx = -1

        def _sort_key(item: tuple[int, dict]) -> tuple[bool, int]:
            return (item[0] != default_input_idx, item[0])

        return sorted(devices, key=_sort_key)

    @staticmethod
    def list_devices() -> None:
        candidates = AudioCapture._get_input_candidates()
        if not candidates:
            print("\nNo audio input devices found.\n")
            return

        best = AudioCapture._deduplicate_devices(candidates)
        best = AudioCapture._sort_devices(best)

        print("\n=== AVAILABLE AUDIO INPUT DEVICES ===")
        print(f"{'#':<4} {'Device Name':<55} {'Channels'}")
        print("-" * 75)
        for display_idx, (orig_idx, dev) in enumerate(best):
            name = dev["name"][:53]
            channels = f"in={dev['max_input_channels']}"
            try:
                default_marker = " [D]" if orig_idx == sd.default.device[0] else ""
            except Exception:
                default_marker = ""
            print(f"  [{display_idx}] {name} | {channels}{default_marker}")
        print("-" * 75)
        print("[D] = default device")
        print("Use --input-device <index> to select\n")

    @classmethod
    def get_real_device_index(cls, display_index: int) -> Optional[int]:
        candidates = cls._get_input_candidates()
        best = cls._deduplicate_devices(candidates)
        best = cls._sort_devices(best)
        if 0 <= display_index < len(best):
            return best[display_index][0]
        return None

    @staticmethod
    def compute_rms(data: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(data, dtype=np.float64))))

    @staticmethod
    def is_silent(data: np.ndarray, threshold: float) -> bool:
        return AudioCapture.compute_rms(data) < threshold

    # ------------------------------------------------------------------
    # Запуск / остановка
    # ------------------------------------------------------------------
    def _resolve_device_id(self) -> Optional[int]:
        """Определить реальный device_id из конфигурации."""
        if self._config.input_device == -1:
            try:
                default_dev = sd.default.device
                device_id = default_dev[0] if default_dev else None
            except Exception:
                device_id = None
            if device_id is None or device_id == -1:
                candidates = self._get_input_candidates()
                device_id = candidates[0][0] if candidates else None
        else:
            device_id = self.get_real_device_index(self._config.input_device)
        return device_id

    def start(self) -> None:
        if self._running:
            logger.warning("Audio capture already running")
            return

        all_devices = sd.query_devices()
        device_id = self._resolve_device_id()

        if device_id is None:
            raise ValueError("No valid audio input device found.")

        if device_id < len(all_devices):
            dev_info = all_devices[device_id]
            if dev_info["max_input_channels"] == 0:
                raise ValueError(
                    f"Device {device_id} ({dev_info['name']}) has no input channels."
                )
            dev_name = dev_info["name"]
        else:
            dev_name = "unknown"

        logger.info(
            "Starting audio capture: device=%d (%s), rate=%d, chunk=%d",
            device_id, dev_name, self._config.sample_rate, self._config.chunk_size,
        )

        self._stream = sd.InputStream(
            device=device_id,
            samplerate=self._config.sample_rate,
            blocksize=self._config.chunk_size,
            channels=1,
            dtype="float32",
            callback=self._audio_callback,
            latency="low",
        )
        self._stream.start()
        self._start_time = time.perf_counter()
        self._running = True
        logger.info("Audio capture started")

    def stop(self) -> None:
        if not self._running:
            return
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        except Exception as exc:
            logger.error("Error closing audio stream: %s", exc)
        finally:
            self._stream = None
            self._running = False
            logger.info("Audio capture stopped")

    def restart(self) -> bool:
        logger.info("Restarting audio stream...")
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as exc:
                logger.warning("Error closing old stream: %s", exc)
            self._stream = None

        self._start_time = time.perf_counter()
        self._last_frame_time = 0.0

        device_id = self._resolve_device_id()
        if device_id is None:
            logger.error("Cannot determine device for restart")
            return False

        try:
            self._stream = sd.InputStream(
                device=device_id,
                samplerate=self._config.sample_rate,
                blocksize=self._config.chunk_size,
                channels=1,
                dtype="float32",
                callback=self._audio_callback,
                latency="low",
            )
            self._stream.start()
            self._running = True
            logger.info("Stream restarted: device=%d", device_id)
            return True
        except Exception as exc:
            logger.error("Failed to restart stream: %s", exc)
            return False

    # ------------------------------------------------------------------
    # Контекстный менеджер
    # ------------------------------------------------------------------
    def __enter__(self) -> "AudioCapture":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()
