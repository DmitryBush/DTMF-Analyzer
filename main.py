"""
Главный модуль оркестрации DTMF-анализатора.

Архитектура (3 потока):
  1. Аудио-поток (внутри sounddevice) → queue.Queue
  2. Поток анализа → забирает чанки, детектирует, обновляет визуализатор
  3. Главный поток → Qt event loop (app.exec)

Использование:
    python main.py [--algorithm goertzel|fft] [--sample-rate 8000|16000]
                   [--chunk-size 512|1024|2048|4096] [--input-device INDEX]
"""
from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import time
from typing import Optional

import numpy as np

from audio_capture import AudioCapture
from config import Config
from dtmf_decoder import DTMFDetector
from visualizer import DTMFVisualizer

logger: logging.Logger = logging.getLogger("dtmf.main")


class DTMFAnalyzer:
    """
    Оркестратор DTMF-анализа в реальном времени.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._audio: Optional[AudioCapture] = None
        self._detector: Optional[DTMFDetector] = None
        self._visualizer: Optional[DTMFVisualizer] = None
        self._running = False
        self._analysis_thread: Optional[threading.Thread] = None
        self._shutdown_event = threading.Event()

    # ------------------------------------------------------------------
    # Инициализация компонентов
    # ------------------------------------------------------------------
    def _setup_components(self) -> None:
        self._audio = AudioCapture(self._config)
        self._test_audio_device()
        self._detector = DTMFDetector(self._config)
        self._detector.set_callback(self._on_dtmf_detected)
        self._visualizer = DTMFVisualizer(self._config)
        logger.info(
            "Components ready: algo=%s, rate=%d, chunk=%d",
            self._config.algorithm, self._config.sample_rate, self._config.chunk_size,
        )

    def _test_audio_device(self) -> None:
        """Быстрый тест аудиоустройства (1 сек вместо 2)."""
        import sounddevice as sd

        device_id = self._audio._resolve_device_id()
        if device_id is None:
            logger.warning("Cannot determine device for testing")
            return

        all_devices = sd.query_devices()
        if device_id >= len(all_devices):
            return

        dev = all_devices[device_id]
        logger.info("Testing device: %s (ID=%d)", dev["name"][:50], device_id)

        rms_values = []
        frame_count = [0]

        def test_callback(indata, frames, time_info, status):
            frame_count[0] += 1
            if indata is not None and len(indata) > 0:
                ch = indata[:, 0] if indata.ndim > 1 else indata
                rms = float(np.sqrt(np.mean(np.square(ch, dtype=np.float64))))
                rms_values.append(rms)

        stream = None
        try:
            stream = sd.InputStream(
                device=device_id,
                samplerate=self._config.sample_rate,
                blocksize=self._config.chunk_size,
                channels=1,
                dtype="float32",
                callback=test_callback,
            )
            stream.start()
            time.sleep(1.0)  # 1 сек вместо 2 — быстрее запуск
            stream.stop()
            stream.close()

            if rms_values:
                max_rms = max(rms_values)
                avg_rms = float(np.mean(rms_values))
                logger.info(
                    "  Test: frames=%d, avg_rms=%.4f, max_rms=%.4f",
                    frame_count[0], avg_rms, max_rms,
                )
                if max_rms > 0.01:
                    logger.info("  Status: OK")
                elif max_rms > 0.001:
                    logger.warning("  Status: WEAK SIGNAL")
                else:
                    logger.error("  Status: NO SIGNAL — check microphone")
            else:
                logger.error("  Status: NO DATA")
        except Exception as e:
            logger.error("  Test error: %s", e)
        finally:
            if stream:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass

    def _on_dtmf_detected(self, symbol: str) -> None:
        logger.info(">>> DTMF DETECTED: '%s'", symbol)

    # ------------------------------------------------------------------
    # Поток анализа
    # ------------------------------------------------------------------
    def _analysis_loop(self) -> None:
        """
        Главный цикл анализа.
        Забирает чанки из очереди, детектирует, обновляет визуализатор.
        """
        logger.info("Analysis loop started")
        last_update = time.perf_counter()
        update_interval = 0.05  # ~20 Hz обновление визуализации
        last_stats = time.perf_counter()
        consecutive_failures = 0

        while not self._shutdown_event.is_set():
            try:
                # Проверяем аудио-поток
                if self._audio and not self._audio._running:
                    logger.warning("Audio stream stopped, restarting...")
                    if self._audio.restart():
                        logger.info("Audio stream restarted")
                    else:
                        logger.error("Cannot restart audio stream")
                        self._shutdown_event.set()
                        break

                # Забираем чанк из очереди (блокирующий с таймаутом)
                chunk = self._audio.get_chunk(timeout=0.05) if self._audio else None
                if chunk is None:
                    continue

                # Детектирование
                symbol = self._detector.detect(chunk) if self._detector else None

                # Обновление визуализатора (не чаще 20 Hz)
                now = time.perf_counter()
                if now - last_update >= update_interval:
                    if self._visualizer:
                        energies = self._detector.last_energies if self._detector else {}
                        self._visualizer.update(
                            audio_data=chunk,
                            energies=energies,
                            detected_symbol=symbol,
                            state_label=self._detector.state.value if self._detector else "IDLE",
                        )
                    last_update = now

                # Статистика каждые 5 сек
                if now - last_stats >= 5.0:
                    stats = self._audio.get_stats() if self._audio else {}
                    logger.info(
                        "Audio: %.0fs | %d frames | %.0f fps | %d xruns | %d drops",
                        stats.get("elapsed_seconds", 0),
                        stats.get("frames", 0),
                        stats.get("fps", 0),
                        stats.get("xruns", 0),
                        stats.get("drops", 0),
                    )
                    last_stats = now

                consecutive_failures = 0

            except Exception as exc:
                consecutive_failures += 1
                logger.error("Analysis error (#%d): %s", consecutive_failures, exc)
                if consecutive_failures > 10:
                    logger.error("Too many consecutive errors, stopping")
                    self._shutdown_event.set()
                    break
                time.sleep(0.05)

        logger.info("Analysis loop stopped")

    # ------------------------------------------------------------------
    # Сигналы
    # ------------------------------------------------------------------
    def _signal_handler(self, signum, frame) -> None:
        sig_name = signal.Signals(signum).name
        logger.info("Received %s, shutting down...", sig_name)
        self.stop()

    # ------------------------------------------------------------------
    # Запуск
    # ------------------------------------------------------------------
    def run(self) -> None:
        """
        Запустить DTMF-анализатор.

        Архитектура:
          - Аудио: звук. поток → очередь
          - Анализ: отдельный поток забирает из очереди
          - GUI: Qt event loop в главном потоке
        """
        logger.info("=" * 60)
        logger.info("DTMF Analyzer starting")
        logger.info("  Algorithm: %s", self._config.algorithm)
        logger.info("  Sample rate: %d Hz", self._config.sample_rate)
        logger.info("  Chunk size: %d", self._config.chunk_size)
        logger.info("  Energy threshold: %.4f", self._config.energy_threshold)
        logger.info("=" * 60)

        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        self._running = True
        self._shutdown_event.clear()

        try:
            self._setup_components()

            # Запуск аудио
            if self._audio:
                self._audio.start()

            # Запуск потока анализа
            self._analysis_thread = threading.Thread(
                target=self._analysis_loop,
                daemon=True,
                name="dtmf-analysis",
            )
            self._analysis_thread.start()

            # Запуск визуализатора + Qt event loop (БЛОКИРУЕТ)
            if self._visualizer:
                logger.info("Running. Press Ctrl+C or close window to stop.")
                self._visualizer.exec()
            else:
                # Без визуализатора — просто ждём
                while not self._shutdown_event.is_set():
                    self._shutdown_event.wait(timeout=0.1)

        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received")
        except Exception as exc:
            logger.error("Fatal error: %s", exc, exc_info=True)
        finally:
            self.stop()

    # ------------------------------------------------------------------
    # Остановка
    # ------------------------------------------------------------------
    def stop(self) -> None:
        if not self._running:
            return
        logger.info("Stopping DTMF Analyzer...")
        self._running = False
        self._shutdown_event.set()

        if self._analysis_thread and self._analysis_thread.is_alive():
            self._analysis_thread.join(timeout=2.0)

        if self._visualizer:
            self._visualizer.stop()
        if self._audio:
            self._audio.stop()

        logger.info("DTMF Analyzer stopped")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DTMF Analyzer — Real-time Dual-Tone Multi-Frequency Detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--algorithm", choices=["goertzel", "fft"], default="goertzel")
    parser.add_argument("--sample-rate", type=int, choices=[8000, 16000], default=8000)
    parser.add_argument("--chunk-size", type=int, choices=[512, 1024, 2048, 4096], default=1024)
    parser.add_argument("--list-devices", action="store_true")
    parser.add_argument("--input-device", type=int, default=-1)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser.parse_args()


def _select_input_device() -> int:
    AudioCapture.list_devices()
    try:
        choice = input("Enter device index (or -1 for default): ").strip()
        return int(choice)
    except (ValueError, EOFError):
        return -1


def main() -> None:
    args = parse_args()

    if args.list_devices:
        AudioCapture.list_devices()
        sys.exit(0)

    input_device = args.input_device
    if input_device == -1 and sys.stdin.isatty():
        input_device = _select_input_device()

    logging.getLogger().setLevel(getattr(logging, args.log_level))

    config = Config(
        sample_rate=args.sample_rate,
        chunk_size=args.chunk_size,
        algorithm=args.algorithm,
        input_device=input_device,
    )

    if args.threshold is not None:
        object.__setattr__(config, "energy_threshold", args.threshold)

    analyzer = DTMFAnalyzer(config)
    analyzer.run()


if __name__ == "__main__":
    main()