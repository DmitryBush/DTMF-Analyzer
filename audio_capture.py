"""
Модуль захвата аудио с микрофона.

Использует sounddevice.InputStream в callback-режиме для минимизации
задержек и предотвращения блокировок. Данные хранятся в потокобезопасном
ring buffer (collections.deque с ограниченным размером).

Особенности:
- Фильтрация только входных устройств (микрофоны)
- Deduplication устройств по имени
- Приоритет WASAPI > ASIO > DirectSound > MME (Windows)
- Display-индексы для удобного выбора пользователем
- Поддержка записи в shared memory для multiprocessing
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Optional

import numpy as np
import sounddevice as sd

from config import Config

if TYPE_CHECKING:
    pass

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

    Использует callback-режим sounddevice для минимальной задержки.
    Данные копируются в ring buffer с фиксированным maxsize —
    при переполнении старые чанки отбрасываются (предотвращение OOM).

    Пример использования:
        >>> config = Config()
        >>> with AudioCapture(config) as ac:
        ...     ac.start()
        ...     chunk = ac.get_chunk()
        ...     ac.stop()
    """

    def __init__(self, config: Config) -> None:
        """
        Инициализация захвата аудио.

        Args:
            config: Объект конфигурации приложения.
        """
        self._config: Config = config
        self._buffer: deque[np.ndarray] = deque(maxlen=10)
        self._lock: threading.Lock = threading.Lock()
        self._stream: Optional[sd.InputStream] = None
        self._running: bool = False
        self._latest_chunk: Optional[np.ndarray] = None
        self._history: deque[np.ndarray] = deque(maxlen=200)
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

        Args:
            indata: Входящие данные (N, channels) — float32, диапазон [-1, 1].
            frames: Количество сэмплов в текущем кадре.
            time_info: Информация о времени от sounddevice.
            status: Флаги статуса (overload, underflow и т.д.).
        """
        # Счётчик кадров и тайминг для диагностики
        self._frame_count += 1
        self._last_frame_time = time.perf_counter()

        if status:
            # Проверяем статус потока безопасно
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

        # Моно-сигнал: берём первый канал
        if indata.ndim > 1:
            data: np.ndarray = indata[:, 0]
        else:
            data = indata

        # Копируем данные — критически важно не делать ничего тяжелого
        with self._lock:
            self._latest_chunk = data.copy()
            self._buffer.append(data.copy())
            self._history.append(data.copy())

    # ------------------------------------------------------------------
    # Публичные методы
    # ------------------------------------------------------------------
    def get_chunk(self) -> Optional[np.ndarray]:
        """
        Получить последний аудио-чанк.

        Returns:
            Массив numpy (N,) с сэмплами float64, или None если нет данных.
        """
        with self._lock:
            if self._latest_chunk is None:
                return None
            return self._latest_chunk.copy()

    def get_history(self) -> np.ndarray:
        """
        Получить историю захваченных данных для осциллограммы.

        Returns:
            Объединённый массив всех доступных сэмплов.
        """
        with self._lock:
            if not self._history:
                return np.array([], dtype=np.float64)
            return np.concatenate(list(self._history), axis=0)

    def get_stats(self) -> dict:
        """
        Получить статистику захвата для диагностики.

        Returns:
            Словарь со статистикой:
            - running: bool — работает ли поток
            - frames: int — обработано кадров
            - xruns: int — переполнений буфера
            - buffer_size: int — размер буфера
            - history_size: int — размер истории
            - elapsed_seconds: float — время работы
            - fps: float — кадров в секунду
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
        """
        Получить имя host API для устройства.

        Args:
            device_index: Индекс устройства в sd.query_devices().

        Returns:
            Имя host API (WASAPI, ASIO, MME, DirectSound и т.д.).
        """
        try:
            for api in sd.query_hostapis():
                if device_index in api.get("devices", []):
                    return api.get("name", "Unknown")
        except Exception:
            pass
        return "Unknown"

    @staticmethod
    def _get_input_candidates() -> list[tuple[int, dict]]:
        """
        Получить список всех устройств с входными каналами.

        Returns:
            Список кортежей (индекс, dict_устройства).
        """
        all_devices = sd.query_devices()
        return [
            (i, dev) for i, dev in enumerate(all_devices)
            if dev["max_input_channels"] > 0
        ]

    @staticmethod
    def _deduplicate_devices(
            candidates: list[tuple[int, dict]],
    ) -> list[tuple[int, dict]]:
        """
        Deduplicate устройств по имени с приоритетом WASAPI.

        Args:
            candidates: Список входных устройств.

        Returns:
            Список уникальных устройств (лучший вариант каждого имени).
        """
        # Группируем по имени (case-insensitive)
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
                # Сортируем по приоритету host API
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
        """
        Сортировать устройства: DEFAULT сначала, затем по индексу.

        Args:
            devices: Список устройств.

        Returns:
            Отсортированный список.
        """
        default_dev = sd.default.device
        default_input_idx = default_dev[0] if default_dev else -1

        def _sort_key(item: tuple[int, dict]) -> tuple[bool, int]:
            idx = item[0]
            return (idx != default_input_idx, idx)

        return sorted(devices, key=_sort_key)

    @staticmethod
    def list_devices() -> None:
        """
        Вывести список доступных входных аудиоустройств.

        - Показывает только устройства с входными каналами (микрофоны)
        - Deduplicates по имени устройства
        - Приоритет: WASAPI > ASIO > DirectSound > MME
        - Default устройство отмечено ★

        Пример:
            >>> AudioCapture.list_devices()
        """
        candidates = AudioCapture._get_input_candidates()

        if not candidates:
            print("\nNo audio input devices found on this system.\n")
            return

        # Deduplication
        best = AudioCapture._deduplicate_devices(candidates)

        # Сортировка: DEFAULT сначала
        best = AudioCapture._sort_devices(best)

        # Вывод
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
        """
        Преобразовать display-индекс из list_devices() в реальный индекс устройства.

        Args:
            display_index: Индекс из deduplicated списка (0, 1, 2, ...).

        Returns:
            Реальный индекс устройства sounddevice или None.
        """
        candidates = cls._get_input_candidates()
        best = cls._deduplicate_devices(candidates)
        best = cls._sort_devices(best)

        if 0 <= display_index < len(best):
            return best[display_index][0]
        return None

    @staticmethod
    def compute_rms(data: np.ndarray) -> float:
        """
        Вычислить среднеквадратичное значение (RMS) сигнала.

        Args:
            data: Массив сэмплов.

        Returns:
            Значение RMS (float).
        """
        return float(np.sqrt(np.mean(np.square(data.astype(np.float64)))))

    @staticmethod
    def is_silent(data: np.ndarray, threshold: float) -> bool:
        """
        Проверить, является ли сигнал тишиной (энергия ниже порога).

        Args:
            data: Массив сэмплов.
            threshold: Порог RMS.

        Returns:
            True если RMS < threshold.
        """
        return AudioCapture.compute_rms(data) < threshold

    def start(self) -> None:
        """
        Запустить захват аудио.

        Raises:
            ValueError: Если устройство не найдено или не имеет входных каналов.
            sd.PortAudioError: Если PortAudio не может открыть поток.
        """
        if self._running:
            logger.warning("Audio capture already running")
            return

        all_devices = sd.query_devices()

        # Определяем device_id
        if self._config.input_device == -1:
            # Используем default input device
            default_dev = sd.default.device
            device_id = default_dev[0] if default_dev else None

            # Fallback: первое доступное input-устройство
            if device_id is None or device_id == -1:
                candidates = self._get_input_candidates()
                if candidates:
                    device_id = candidates[0][0]
                else:
                    device_id = None
        else:
            # Пользователь указал display-индекс — преобразуем в реальный
            device_id = self.get_real_device_index(self._config.input_device)

        if device_id is None:
            raise ValueError(
                "No valid audio input device. Check your microphone connection."
            )

        # Валидация: устройство действительно имеет входные каналы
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
            # finished_callback убран — вызывает premature stop
            latency='low',  # Минимальная задержка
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
        """Остановить захват аудио."""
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

    def _on_stream_finished(self) -> None:
        """Вызывается когда поток аудио завершается (неожиданно)."""
        elapsed: float = time.perf_counter() - self._start_time if self._start_time else 0
        time_since_last_frame: float = (
            time.perf_counter() - self._last_frame_time
            if self._last_frame_time
            else 0
        )
        device_id = self._stream.device if self._stream else "unknown"

        logger.error("=" * 60)
        logger.error("AUDIO STREAM FINISHED!")
        logger.error("  Duration: %.1f seconds", elapsed)
        logger.error("  Frames processed: %d", self._frame_count)
        logger.error("  Xruns (overruns): %d", self._xrun_count)
        logger.error("  Time since last frame: %.3f seconds", time_since_last_frame)
        logger.error("  Device ID: %s", device_id)
        logger.error("")
        logger.error("Possible causes:")
        logger.error("  1. Device was disconnected or disabled")
        logger.error("  2. Device is exclusive-mode locked by another app")
        logger.error("  3. Buffer size/sample rate incompatible with device")
        logger.error("  4. PortAudio internal error")
        logger.error("")
        logger.error("Suggested fixes:")
        logger.error("  - Try a different device: --input-device <INDEX>")
        logger.error("  - Try different chunk size: --chunk-size 512")
        logger.error("  - Close other audio apps (Discord, browsers, etc.)")
        logger.error("  - Run: python test_audio.py --list")
        logger.error("=" * 60)
        self._running = False

    def restart(self) -> bool:
        """
        Перезапустить аудио-поток.

        Returns:
            True если поток успешно перезапущен, False в случае ошибки.
        """
        logger.info("restart() called, current _running=%s", self._running)

        # Всегда закрываем старый поток перед перезапуском
        if self._stream is not None:
            try:
                logger.info("Closing old stream before restart...")
                self._stream.stop()
                self._stream.close()
                logger.info("Old stream closed")
            except Exception as exc:
                logger.warning("Error closing old stream: %s", exc)
            self._stream = None

        # Восстанавливаем состояние
        self._start_time = time.perf_counter()
        self._last_frame_time = 0.0
        # Не сбрасываем frame_count и xrun_count — они для статистики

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
                # finished_callback убран — вызывает premature stop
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

    # ------------------------------------------------------------------
    # Контекстный менеджер
    # ------------------------------------------------------------------
    def __enter__(self) -> "AudioCapture":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore[no-untyped-def]
        self.stop()


# ===========================================================================
# AudioCaptureShared — захват аудио с отправкой в Queue
# ===========================================================================

class AudioCaptureShared:
    """
    Захват аудио с отправкой в multiprocessing.Queue.

    Используется для передачи аудио из основного процесса (audio callback)
    в worker process через Queue.

    Callback отправляет данные в Queue без блокировок.

    Пример:
        >>> config = Config()
        >>> audio_q = mp.Queue(maxsize=20)
        >>> ac = AudioCaptureShared(config, audio_q)
        >>> ac.start()
        >>> # audio callback sends to audio_q automatically
        >>> ac.stop()
    """

    def __init__(
            self,
            config: Config,
            audio_q,
    ) -> None:
        """
        Args:
            config: Объект конфигурации.
            audio_q: multiprocessing.Queue для отправки аудио.
        """
        self._config: Config = config
        self._audio_q = audio_q
        self._stream: Optional[sd.InputStream] = None
        self._running: bool = False
        self._latest_chunk: Optional[np.ndarray] = None
        self._lock: threading.Lock = threading.Lock()
        # Статистика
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
        Callback-функция sounddevice. Отправляет данные в Queue.

        Критически важно: минимум операций, нет аллокаций памяти.
        Все тяжёлые операции (DTMF-анализ) выполняются в worker process.

        Args:
            indata: Входящие данные (N, channels) — float32, диапазон [-1, 1].
            frames: Количество сэмплов в текущем кадре.
            time_info: Информация о времени от sounddevice.
            status: Флаги статуса.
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

        # Моно-сигнал: берём первый канал
        if indata.ndim > 1:
            data: np.ndarray = indata[:, 0]
        else:
            data = indata

        # Копия для main process (для визуализации)
        with self._lock:
            self._latest_chunk = data.copy()

        # Отправка в Queue для worker process
        try:
            self._audio_q.put(data, block=False)
        except Exception:
            # Queue full — пропускаем кадр (не критично)
            pass

    # ------------------------------------------------------------------
    # Публичные методы
    # ------------------------------------------------------------------
    def get_chunk(self) -> Optional[np.ndarray]:
        """
        Получить последний аудио-чанк (для визуализации в main process).

        Returns:
            Массив numpy с сэмплами, или None если нет данных.
        """
        with self._lock:
            if self._latest_chunk is None:
                return None
            return self._latest_chunk.copy()

    def get_stats(self) -> dict:
        """
        Получить статистику захвата для диагностики.

        Returns:
            Словарь со статистикой.
        """
        elapsed: float = time.perf_counter() - self._start_time if self._start_time else 0
        return {
            "running": self._running,
            "frames": self._frame_count,
            "xruns": self._xrun_count,
            "elapsed_seconds": elapsed,
            "fps": self._frame_count / elapsed if elapsed > 0 else 0,
        }

    def start(self) -> None:
        """
        Запустить захват аудио.

        Raises:
            ValueError: Если устройство не найдено.
        """
        if self._running:
            logger.warning("Audio capture already running")
            return

        all_devices = sd.query_devices()

        # Определяем device_id
        if self._config.input_device == -1:
            default_dev = sd.default.device
            device_id = default_dev[0] if default_dev else None
            if device_id is None or device_id == -1:
                candidates = AudioCapture._get_input_candidates()
                device_id = candidates[0][0] if candidates else None
        else:
            device_id = AudioCapture.get_real_device_index(self._config.input_device)

        if device_id is None:
            raise ValueError("No valid audio input device.")

        dev_info = all_devices[device_id] if device_id < len(all_devices) else None
        dev_name = dev_info["name"] if dev_info else "unknown"

        logger.info(
            "Starting AudioCaptureShared: device=%d (%s), sample_rate=%d, chunk_size=%d",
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
            latency="low",
        )
        self._stream.start()
        self._start_time = time.perf_counter()
        self._running = True
        logger.info("AudioCaptureShared started")

    def stop(self) -> None:
        """Остановить захват аудио."""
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
            logger.info("AudioCaptureShared stopped")

    # ------------------------------------------------------------------
    # Контекстный менеджер
    # ------------------------------------------------------------------
    def __enter__(self) -> "AudioCaptureShared":
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:  # type: ignore[no-untyped-def]
        self.stop()
