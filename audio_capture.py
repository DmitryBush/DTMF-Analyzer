"""
Модуль захвата аудио с микрофона.

Использует sounddevice.InputStream в callback-режиме для минимизации
задержек и предотвращения блокировок. Данные хранятся в потокобезопасном
ring buffer (collections.deque с ограниченным размером).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Optional

import numpy as np
import sounddevice as sd

from config import Config

logger: logging.Logger = logging.getLogger("dtmf.audio_capture")

# Приоритет host API (чем выше, тем лучше)
_HOST_API_PRIORITY: dict[str, int] = {
    "WASAPI": 100,
    "ASIO": 90,
    "CoreAudio": 80,
    "DirectSound": 20,
    "MME": 10,
    "WaveIn": 5,
}


class AudioCapture:
    """
    Захват аудио с микрофона в реальном времени.
    """

    def __init__(self, config: Config) -> None:
        """
        Инициализация захвата аудио.

        Args:
            config: Объект конфигурации приложения.
        """
        self._config: Config = config
        self._buffer: deque[np.ndarray] = deque(maxlen=30)
        self._lock: threading.Lock = threading.Lock()
        self._stream: Optional[sd.InputStream] = None
        self._running: bool = False
        self._latest_chunk: Optional[np.ndarray] = None
        self._prev_chunk: Optional[np.ndarray] = None
        self._history: deque[np.ndarray] = deque(maxlen=50)
        # Статистика для диагностики
        self._frame_count: int = 0
        self._xrun_count: int = 0
        self._start_time: float = 0.0
        self._last_frame_time: float = 0.0

    # ------------------------------------------------------------------
    # Callback для sounddevice
    # ------------------------------------------------------------------
    def _audio_callback(
            self,
            indata: np.ndarray,
            frames: int,
            time_info: dict,
            status: sd.CallbackFlags,
    ) -> None:
        """
        Callback-функция sounddevice. Вызывается из аудио-потока.
        """
        self._frame_count += 1
        self._last_frame_time = time.perf_counter()

        if status:
            status_str = str(status).lower()
            if "overrun" in status_str or "overload" in status_str:
                self._xrun_count += 1
                if self._xrun_count <= 5 or self._xrun_count % 100 == 0:
                    logger.warning(
                        "Buffer overrun (xrun #%d, frames=%d)",
                        self._xrun_count,
                        self._frame_count,
                    )
            if "underflow" in status_str:
                logger.debug("Buffer underflow (frame %d)", self._frame_count)
            if "input" in status_str and "underflow" not in status_str:
                logger.warning("Input error at frame %d: %s", self._frame_count, status)
            if "output" in status_str:
                logger.warning("Output error at frame %d: %s", self._frame_count, status)

        # Моно-сигнал: берём первый канал и обязательно копируем память
        if indata.ndim > 1:
            data: np.ndarray = indata[:, 0].copy()
        else:
            data = indata.copy()

        with self._lock:
            # Промежуточный чанк с 50% перекрытием (overlap),
            # чтобы сигнал на стыке двух чанков не разрезался пополам
            if self._prev_chunk is not None and len(self._prev_chunk) == len(data):
                half = len(data) // 2
                overlap_chunk = np.concatenate((self._prev_chunk[half:], data[:half]))
                self._buffer.append(overlap_chunk)

            self._prev_chunk = data
            self._latest_chunk = data
            self._buffer.append(data)
            self._history.append(data)

    # ------------------------------------------------------------------
    # Публичные методы
    # ------------------------------------------------------------------
    def get_chunk(self) -> Optional[np.ndarray]:
        """Получить следующий чанк из очереди."""
        with self._lock:
            if not self._buffer:
                return None
            chunk = self._buffer.popleft()
            return chunk.astype(np.float32, copy=False)

    def get_history(self) -> np.ndarray:
        """
        Получить историю захваченных данных для осциллограммы.
        """
        with self._lock:
            if not self._history:
                return np.array([], dtype=np.float32)
            return np.concatenate(list(self._history), axis=0)

    def get_stats(self) -> dict:
        """
        Получить статистику захвата для диагностики.
        """
        elapsed: float = time.perf_counter() - self._start_time if self._start_time else 0
        return {
            "running": self._running,
            "frames": self._frame_count,
            "xruns": self._xrun_count,
            "buffer_size": len(self._buffer),
            "history_size": len(self._history),
            "elapsed_seconds": elapsed,
            "fps": self._frame_count / elapsed if elapsed > 0 else 0,
        }

    # ------------------------------------------------------------------
    # Утилиты для работы с устройствами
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
    def _deduplicate_devices(
            candidates: list[tuple[int, dict]],
    ) -> list[tuple[int, dict]]:
        seen: dict[str, list[tuple[int, dict]]] = {}
        for idx, dev in candidates:
            name_key = dev["name"].strip().lower()
            if name_key not in seen:
                seen[name_key] = []
            seen[name_key].append((idx, dev))

        result: list[tuple[int, dict]] = []
        for name_key, variants in seen.items():
            if len(variants) == 1:
                result.append(variants[0])
            else:
                def _api_priority(item: tuple[int, dict]) -> int:
                    dev_idx = item[0]
                    api_name = AudioCapture._get_device_host_api(dev_idx)
                    return _HOST_API_PRIORITY.get(api_name, 0)

                variants.sort(key=_api_priority, reverse=True)
                result.append(variants[0])

        return result

    @staticmethod
    def _sort_devices(
            devices: list[tuple[int, dict]],
    ) -> list[tuple[int, dict]]:
        default_dev = sd.default.device
        default_input_idx = default_dev[0] if default_dev else -1

        def _sort_key(item: tuple[int, dict]) -> tuple[bool, int]:
            idx = item[0]
            return (idx != default_input_idx, idx)

        return sorted(devices, key=_sort_key)

    @staticmethod
    def list_devices() -> None:
        candidates = AudioCapture._get_input_candidates()

        if not candidates:
            print("\nNo audio input devices found on this system.\n")
            return

        best = AudioCapture._deduplicate_devices(candidates)
        best = AudioCapture._sort_devices(best)

        print("\n=== AVAILABLE AUDIO INPUT DEVICES ===")
        print(f"{'#':<4} {'Device Name':<55} {'Channels'}")
        print("-" * 75)

        for display_idx, (orig_idx, dev) in enumerate(best):
            name = dev["name"]
            if len(name) > 53:
                name = name[:50] + ".."
            channels = f"in={dev['max_input_channels']}"
            default_marker = " [D]" if orig_idx == sd.default.device[0] else ""
            print(f"  [{display_idx}] {name} | {channels}{default_marker}")

        print("-" * 75)
        print("[D] = default device")
        print("Use --input-device <index> to select a device\n")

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
        return float(np.sqrt(np.mean(np.square(data.astype(np.float32)))))

    @staticmethod
    def is_silent(data: np.ndarray, threshold: float) -> bool:
        return AudioCapture.compute_rms(data) < threshold

    def start(self) -> None:
        if self._running:
            logger.warning("Audio capture already running")
            return

        all_devices = sd.query_devices()

        if self._config.input_device == -1:
            default_dev = sd.default.device
            device_id = default_dev[0] if default_dev else None

            if device_id is None or device_id == -1:
                candidates = self._get_input_candidates()
                if candidates:
                    device_id = candidates[0][0]
                else:
                    device_id = None
        else:
            device_id = self.get_real_device_index(self._config.input_device)

        if device_id is None:
            raise ValueError(
                "No valid audio input device. Check your microphone connection."
            )

        if device_id < len(all_devices):
            dev_info = all_devices[device_id]
            if dev_info["max_input_channels"] == 0:
                raise ValueError(
                    f"Device {device_id} ({dev_info['name']}) has no input channels. "
                    "Please select an input device (microphone)."
                )
            dev_name = dev_info["name"]
        else:
            dev_name = "unknown"

        logger.info(
            "Starting audio capture: device=%d (%s), sample_rate=%d, chunk_size=%d",
            device_id,
            dev_name,
            self._config.sample_rate,
            self._config.chunk_size,
        )

        self._stream = sd.InputStream(
            device=device_id,
            samplerate=self._config.sample_rate,
            blocksize=self._config.chunk_size,
            channels=1,
            callback=self._audio_callback,
            latency='low',
        )
        self._stream.start()
        self._start_time = time.perf_counter()
        self._running = True
        logger.info(
            "Audio capture started: device=%d, rate=%d, chunk=%d, latency=low",
            device_id,
            self._config.sample_rate,
            self._config.chunk_size,
        )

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
        logger.info("restart() called, current _running=%s", self._running)

        if self._stream is not None:
            try:
                logger.info("Closing old stream before restart...")
                self._stream.stop()
                self._stream.close()
                logger.info("Old stream closed")
            except Exception as exc:
                logger.warning("Error closing old stream: %s", exc)
            self._stream = None

        self._start_time = time.perf_counter()
        self._last_frame_time = 0.0

        all_devices = sd.query_devices()
        device_id = self._config.input_device

        if device_id == -1:
            default_dev = sd.default.device
            device_id = default_dev[0] if default_dev else None
            if device_id is None or device_id == -1:
                candidates = self._get_input_candidates()
                device_id = candidates[0][0] if candidates else None
        else:
            device_id = self.get_real_device_index(device_id)

        if device_id is None:
            logger.error("Cannot determine device for restart")
            return False

        if device_id < len(all_devices):
            dev_info = all_devices[device_id]
            dev_name = dev_info["name"]
        else:
            dev_name = "unknown"

        try:
            self._stream = sd.InputStream(
                device=device_id,
                samplerate=self._config.sample_rate,
                blocksize=self._config.chunk_size,
                channels=1,
                callback=self._audio_callback,
                latency='low',
            )
            self._stream.start()
            self._running = True
            logger.info(
                "Stream restarted: device=%d (%s)",
                device_id,
                dev_name,
            )
            return True
        except Exception as exc:
            logger.error("Failed to restart stream: %s", exc)
            return False

    def __enter__(self) -> "AudioCapture":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()