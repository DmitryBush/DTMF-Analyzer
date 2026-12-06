"""
Контроллер однократного захвата DTMF (--once).

INIT -> LISTENING -> CAPTURED -> FROZEN -> [R] -> LISTENING

Что изменилось:
  * шумовой пол реально используется (адаптивный RMS-порог детектора);
  * аналитический кадр ВЫБИРАЕТСЯ внутри контекста (максимум энергии DTMF),
    а не берётся «последний чанк», который часто оказывается паузой;
  * метаданные пересчитываются по выбранному кадру -> цифры в отчёте
    совпадают с картинкой;
  * rearm() только сбрасывает состояние (раньше сам запускал второй цикл);
  * ручной триггер реализован (Enter в консоли).

Зависимости: numpy + stdlib (+ sounddevice только для имени устройства).
"""
from __future__ import annotations

import logging
import sys
import threading
import time
from enum import Enum
from typing import Dict, List, Optional

import numpy as np
from numpy.typing import NDArray

from audio_capture import AudioCapture
from config import Config
from dsp_utils import pick_frame, rms
from dtmf_decoder import DTMFDetector

logger: logging.Logger = logging.getLogger("dtmf.single_shot")


class ShotState(Enum):
    INIT = "init"
    LISTENING = "listening"
    CAPTURED = "captured"
    FROZEN = "frozen"


class SingleShotController:
    """Захват первого подтверждённого DTMF-символа и выбор лучшего кадра."""

    def __init__(self, cfg: Config, source: AudioCapture, detector: DTMFDetector,
                 visualizer=None) -> None:
        self._cfg = cfg
        self._source = source
        self._detector = detector
        self._visualizer = visualizer
        self._state: ShotState = ShotState.INIT
        self._context: Optional[NDArray[np.float64]] = None
        self._frame: Optional[NDArray[np.float64]] = None
        self._frame_offset: int = 0
        self._frame_score: float = 0.0
        self._captured_meta: Optional[Dict] = None
        self._trigger_meta: Optional[Dict] = None
        self._noise_floor: float = 0.0
        self._timeout_event = threading.Event()
        self._capture_event = threading.Event()
        self._manual_event = threading.Event()
        self._manual_thread: Optional[threading.Thread] = None
        self._device_name: str = "default"

    # ---------------- инициализация ----------------
    def _resolve_device_name(self) -> str:
        try:
            import sounddevice as sd
            idx = self._cfg.input_device
            if idx is not None and idx >= 0:
                getter = getattr(type(self._source), "get_real_device_index", None)
                real = getter(idx) if getter else idx
            else:
                real = sd.default.device[0]
            devices = sd.query_devices()
            if real is not None and 0 <= int(real) < len(devices):
                return str(devices[int(real)]["name"])[:48]
        except Exception as exc:
            logger.debug("Не удалось определить имя устройства: %s", exc)
        return "default"

    def _init_noise_floor(self) -> None:
        """~0.5 с тишины -> медиана RMS -> адаптивный порог детектора."""
        logger.info("Измерение шумового пола (~0.5 с)...")
        samples: List[float] = []
        deadline = time.perf_counter() + 0.5
        while time.perf_counter() < deadline:
            chunk = self._source.get_chunk()
            if chunk is not None and len(chunk):
                samples.append(rms(chunk))
            else:
                time.sleep(0.001)
        self._noise_floor = float(np.median(samples)) if samples else 0.0
        self._detector.set_noise_floor(self._noise_floor)
        logger.info("Шумовой пол: %.4f -> порог RMS: %.4f",
                    self._noise_floor, self._detector.threshold)

    def _start_manual_watcher(self) -> None:
        """Ручной триггер: Enter в консоли (один поток на весь срок жизни)."""
        if self._manual_thread is not None:
            return
        if not sys.stdin.isatty():
            logger.warning("trigger=manual: stdin не tty, ручной триггер недоступен")
            return

        def _watch() -> None:
            while True:
                try:
                    input()
                except (EOFError, OSError):
                    return
                self._manual_event.set()

        self._manual_thread = threading.Thread(target=_watch, daemon=True,
                                               name="dtmf-manual-trigger")
        self._manual_thread.start()
        logger.info("Ручной триггер: нажмите Enter для захвата")

    # ---------------- захват ----------------
    def _capture(self, trigger_type: str) -> None:
        context = np.asarray(self._source.get_history(), dtype=np.float64).ravel()
        n_ctx = int(self._cfg.context_seconds * self._cfg.sample_rate)
        if len(context) > n_ctx:
            context = context[-n_ctx:]
        N, fs = self._cfg.chunk_size, self._cfg.sample_rate
        if self._cfg.frame_select == "best" and len(context) >= N:
            start, score = pick_frame(context, N, fs, self._cfg.all_dtmf_freqs,
                                      self._cfg.frame_hop)
        else:
            start, score = max(0, len(context) - N), 0.0
        frame = context[start:start + N]
        if len(frame) < N:
            frame = np.pad(frame, (0, N - len(frame)))

        self._trigger_meta = dict(self._detector.last_meta)
        meta = self._detector.measure(frame)          # метаданные ровно по этому кадру
        meta["trigger"] = trigger_type
        meta["trigger_symbol"] = self._trigger_meta.get("symbol")
        meta["frame_offset"] = start
        meta["frame_score"] = score
        if not meta.get("symbol"):
            meta["symbol"] = self._trigger_meta.get("symbol")

        self._context = context
        self._frame = frame
        self._frame_offset = start
        self._frame_score = score
        self._captured_meta = meta
        self._capture_event.set()
        logger.info("Захват: %s | кадр %d..%d (%.0f..%.0f мс), score=%.3f",
                    trigger_type, start, start + N, 1000 * start / fs,
                    1000 * (start + N) / fs, score)

    def _listening_loop(self) -> None:
        logger.info("Прослушивание (триггер: %s, таймаут: %.1f с)...",
                    self._cfg.trigger, self._cfg.capture_timeout)
        start_time = time.perf_counter()
        frames = 0
        while not self._capture_event.is_set():
            if time.perf_counter() - start_time >= self._cfg.capture_timeout:
                logger.warning("Таймаут прослушивания (%.1f с)", self._cfg.capture_timeout)
                self._timeout_event.set()
                break
            chunk = self._source.get_chunk()
            if chunk is None or len(chunk) == 0:
                time.sleep(0.001)
                continue
            frames += 1
            if frames % 30 == 0:
                logger.debug("Live RMS: %.4f | noise floor: %.4f", rms(chunk), self._noise_floor)
            if self._cfg.trigger == "dtmf":
                symbol = self._detector.detect(chunk)
                if symbol is not None:
                    self._capture(f"DTMF '{symbol}'")
                    break
            elif self._cfg.trigger == "level":
                value = rms(chunk)
                if value > self._detector.threshold:
                    self._capture(f"level (RMS={value:.4f})")
                    break
            elif self._cfg.trigger == "manual":
                if self._manual_event.is_set():
                    self._manual_event.clear()
                    self._capture("manual (Enter)")
                    break
        if not self._capture_event.is_set():
            logger.info("Прослушивание завершено: %d кадров", frames)

    # ---------------- запуск ----------------
    def run(self) -> Optional[str]:
        self._capture_event.clear()
        self._timeout_event.clear()
        self._manual_event.clear()
        self._device_name = self._resolve_device_name()
        self._state = ShotState.INIT
        logger.info("=" * 50)
        logger.info("Single-shot: устройство=%s, триггер=%s, таймаут=%.1f с",
                    self._device_name, self._cfg.trigger, self._cfg.capture_timeout)
        logger.info("Кадр: N=%d, N·T=%.1f мс, Δf=%.2f Гц",
                    self._cfg.chunk_size, self._cfg.frame_ms, self._cfg.df)
        logger.info("=" * 50)
        self._init_noise_floor()
        if self._cfg.trigger == "manual":
            self._start_manual_watcher()
        self._state = ShotState.LISTENING
        self._listening_loop()
        if self._capture_event.is_set() and self._frame is not None:
            self._state = ShotState.FROZEN
            symbol = (self._captured_meta or {}).get("symbol")
            if symbol is None and self._cfg.trigger != "dtmf":
                symbol = "?"
            logger.info("FROZEN. Символ: %s", symbol)
            return symbol
        logger.warning("DTMF не обнаружен за %.1f с", self._cfg.capture_timeout)
        return None

    def rearm(self) -> None:
        """Только сброс состояния. Цикл запускает вызывающая сторона (main)."""
        logger.info("Rearm: сброс состояния")
        self._capture_event.clear()
        self._timeout_event.clear()
        self._manual_event.clear()
        self._context = None
        self._frame = None
        self._captured_meta = None
        self._trigger_meta = None
        self._frame_offset = 0
        self._detector.reset()
        self._state = ShotState.INIT

    # ---------------- свойства ----------------
    @property
    def state(self) -> ShotState:
        return self._state

    @property
    def captured_context(self) -> Optional[NDArray[np.float64]]:
        """Полный контекст (~1 с)."""
        return self._context

    @property
    def captured_frame(self) -> Optional[NDArray[np.float64]]:
        """Совместимость со старым кодом: это КОНТЕКСТ, а не кадр N отсчётов."""
        return self._context

    @property
    def analysis_frame(self) -> Optional[NDArray[np.float64]]:
        """Выбранный аналитический кадр (N = 2^n отсчётов)."""
        return self._frame

    @property
    def frame_offset(self) -> int:
        return self._frame_offset

    @property
    def frame_score(self) -> float:
        return self._frame_score

    @property
    def captured_meta(self) -> Optional[Dict]:
        return self._captured_meta

    @property
    def device_name(self) -> str:
        return self._device_name

    @property
    def noise_floor(self) -> float:
        return self._noise_floor