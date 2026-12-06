"""
Контроллер однократного захвата DTMF-сигнала (--once).

Машина состояний:
    INIT → LISTENING → CAPTURED → FROZEN → [R] → LISTENING

Использование:
    >>> from single_shot import SingleShotController
    >>> ctrl = SingleShotController(cfg, source, detector, view)
    >>> ctrl.run()  # blocks until capture or timeout
"""

from __future__ import annotations

import logging
import threading
import time
from enum import Enum
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from audio_capture import AudioCapture
from config import Config
from dtmf_decoder import DTMFDetector
from visualizer import DTMFVisualizer

logger: logging.Logger = logging.getLogger("dtmf.single_shot")


class ShotState(Enum):
    """Состояния машины однократного захвата."""

    INIT = "init"
    LISTENING = "listening"
    CAPTURED = "captured"
    FROZEN = "frozen"


class SingleShotController:
    """
    Контроллер однократного захвата первого подтверждённого DTMF-символа.

    Аргументы:
        cfg: Конфигурация.
        source: Источник аудио (AudioCapture).
        detector: Детектор DTMF.
        visualizer: Визуализатор (для живого RMS).
    """

    def __init__(
            self,
            cfg: Config,
            source: AudioCapture,
            detector: DTMFDetector,
            visualizer: Optional[DTMFVisualizer] = None,
    ) -> None:
        self._cfg: Config = cfg
        self._source: AudioCapture = source
        self._detector: DTMFDetector = detector
        self._visualizer: Optional[DTMFVisualizer] = visualizer
        self._state: ShotState = ShotState.INIT
        self._captured_frame: Optional[NDArray[np.float64]] = None
        self._captured_meta: Optional[Dict] = None
        self._noise_floor: float = 0.0
        self._timeout_event: threading.Event = threading.Event()
        self._capture_event: threading.Event = threading.Event()
        self._device_name: str = "default"

    # ------------------------------------------------------------------
    # Инициализация
    # ------------------------------------------------------------------
    def _init_noise_floor(self) -> None:
        """
        Измерить шумовой пол за ~0.5 с тишины.
        Выводить живой RMS в консоль.
        """
        logger.info("Измерение шумового пола (~0.5 с)...")
        rms_samples: list[float] = []
        deadline: float = time.perf_counter() + 0.5

        while time.perf_counter() < deadline:
            chunk: Optional[NDArray[np.float64]] = self._source.get_chunk()
            if chunk is not None and len(chunk) > 0:
                rms: float = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
                rms_samples.append(rms)
                if len(rms_samples) % 5 == 0:
                    logger.debug("  Текущий RMS: %.4f", rms)

        if rms_samples:
            self._noise_floor = float(np.median(rms_samples))
            logger.info("Шумовой пол (медиана RMS): %.4f", self._noise_floor)
        else:
            self._noise_floor = 0.0
            logger.warning("Не удалось измерить шумовой пол")

    # ------------------------------------------------------------------
    # Основной цикл
    # ------------------------------------------------------------------
    def _listening_loop(self) -> None:
        """
        Цикл прослушивания.

        Триггеры:
            'dtmf' — через detector.detect()
            'level' — RMS > порога
            'manual' — ожидает флага от клавиши (не реализован в потоке)
        """
        logger.info("Начало прослушивания (триггер: %s, таймаут: %.1fs)...",
                    self._cfg.trigger, self._cfg.capture_timeout)

        start_time: float = time.perf_counter()
        frame_count: int = 0
        last_rms_display: float = 0.0

        while not self._capture_event.is_set():
            # Проверка таймаута
            elapsed: float = time.perf_counter() - start_time
            if elapsed >= self._cfg.capture_timeout:
                logger.warning("Таймаут прослушивания (%.1fs).", self._cfg.capture_timeout)
                self._timeout_event.set()
                break

            # Чтение чанка
            chunk: Optional[NDArray[np.float64]] = self._source.get_chunk()
            if chunk is None or len(chunk) == 0:
                time.sleep(0.001)
                continue

            frame_count += 1

            # Живой RMS
            rms: float = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2)))
            if frame_count % 30 == 0:
                logger.debug("  Live RMS: %.4f | Noise floor: %.4f", rms, self._noise_floor)

            triggered: bool = False
            trigger_type: str = ""

            if self._cfg.trigger == "dtmf":
                # Стандартный DTMF-детект
                symbol: Optional[str] = self._detector.detect(chunk)
                if symbol is not None:
                    triggered = True
                    trigger_type = f"DTMF '{symbol}'"

            elif self._cfg.trigger == "level":
                # Триггер по уровню сигнала
                if rms > self._cfg.energy_threshold:
                    triggered = True
                    trigger_type = f"level (RMS={rms:.4f})"

            elif self._cfg.trigger == "manual":
                # Ручной триггер — не срабатывает автоматически
                # Ожидает нажатия клавиши в GUI (реализуется через AnalysisView)
                pass

            if triggered:
                # Копируем аналитический фрейм + контекст из ring buffer
                context: NDArray[np.float64] = self._source.get_history()
                # Берём последние context_seconds из истории
                n_context: int = int(self._cfg.context_seconds * self._cfg.sample_rate)
                if len(context) > n_context:
                    context = context[-n_context:]

                meta: Dict = self._detector.last_meta
                self._captured_frame = context
                self._captured_meta = meta
                self._capture_event.set()
                logger.info("Захват выполнен! Триггер: %s", trigger_type)
                break

        if not self._capture_event.is_set():
            logger.info("Прослушивание завершено: %d фреймов", frame_count)

    # ------------------------------------------------------------------
    # Запуск
    # ------------------------------------------------------------------
    def run(self) -> Optional[str]:
        """
        Запустить полный цикл однократного захвата.

        Returns:
            Обнаруженный символ или None (при таймауте).
        """
        # Определяем имя устройства
        try:
            import sounddevice as sd
            dev_id = self._source._config.input_device
            if dev_id == -1:
                dev_id = sd.default.device[0]
            all_devs = sd.query_devices()
            if 0 <= dev_id < len(all_devs):
                self._device_name = all_devs[dev_id]["name"][:40]
        except Exception:
            self._device_name = "default"

        # INIT: проверка микрофона и замер шумового пола
        logger.info("=" * 50)
        logger.info("Single-shot mode: INIT")
        logger.info("  Device: %s", self._device_name)
        logger.info("  Trigger: %s", self._cfg.trigger)
        logger.info("  Timeout: %.1fs", self._cfg.capture_timeout)
        logger.info("=" * 50)

        self._state = ShotState.INIT
        self._init_noise_floor()

        # LISTENING
        self._state = ShotState.LISTENING
        logger.info("LISTENING...")
        self._listening_loop()

        # CAPTURED → FROZEN
        if self._capture_event.is_set() and self._captured_frame is not None:
            self._state = ShotState.CAPTURED
            self._state = ShotState.FROZEN
            symbol: Optional[str] = self._captured_meta.get("symbol") if self._captured_meta else None
            logger.info("FROZEN. Symbol: %s", symbol)
            return symbol
        else:
            logger.warning("Не обнаружен DTMF-сигнал за %.1fs", self._cfg.capture_timeout)
            return None

    def rearm(self) -> None:
        """Перезарядка: сброс состояния в LISTENING."""
        logger.info("Rearm: сброс состояния → LISTENING")
        self._capture_event.clear()
        self._timeout_event.clear()
        self._captured_frame = None
        self._captured_meta = None
        self._state = ShotState.LISTENING
        # Сброс debounce-детектора
        self._detector._reset_debounce()
        self._listening_loop()

    @property
    def state(self) -> ShotState:
        """Текущее состояние машины."""
        return self._state

    @property
    def captured_frame(self) -> Optional[NDArray[np.float64]]:
        """Сохранённый захваченный фрейм."""
        return self._captured_frame

    @property
    def captured_meta(self) -> Optional[Dict]:
        """Сохранённые метаданные захвата."""
        return self._captured_meta
