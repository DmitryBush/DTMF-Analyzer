"""
Главный модуль оркестрации DTMF-анализатора.

Архитектура multiprocessing:
    Main Process (основной процесс):
    - AudioCaptureShared: захват аудио через sounddevice callback
    - SharedMemoryRingBuffer: zero-copy передача в worker
    - DTMFVisualizer: визуализация matplotlib
    - Analysis loop: получение результатов из worker Queue

    Worker Process (отдельный процесс, обход GIL):
    - GoertzelDecoderVectorized: векторизованный анализ DTMF
    - DTMFDetector: debounce, twist detection
    - Отправка результатов через multiprocessing.Queue

Обеспечивает graceful shutdown при SIGINT/SIGTERM.

Использование:
    python main.py [--algorithm goertzel|goertzel_vec|fft]
                   [--sample-rate 8000|16000] [--chunk-size 512|1024|2048|4096]
                   [--input-device INDEX]
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import signal
import sys
import threading
import time
from queue import Empty as QueueEmpty
from typing import Dict, Optional

import numpy as np

from audio_capture import AudioCapture, AudioCaptureShared
from config import Config
from dtmf_decoder import DTMFDetector
from dtmf_process import SharedMemoryRingBuffer, _worker_entry
from visualizer import DTMFVisualizer

logger: logging.Logger = logging.getLogger("dtmf.main")


class DTMFAnalyzer:
    """
    Оркестратор DTMF-анализа в реальном времени.

    Управляет жизненным циклом:
    - AudioCaptureShared (основной процесс): захват аудио
    - SharedMemoryRingBuffer: zero-copy передача в worker
    - DTMFWorker (worker process): CPU-bound анализ DTMF
    - DTMFVisualizer (основной процесс): визуализация
    - Analysis loop (основной процесс): получение результатов из Queue

    Пример:
        >>> config = Config()
        >>> analyzer = DTMFAnalyzer(config)
        >>> analyzer.run()
    """

    def __init__(self, config: Config) -> None:
        """
        Args:
            config: Объект конфигурации.
        """
        self._config: Config = config
        self._audio: Optional[AudioCaptureShared] = None
        self._shared_buf: Optional[SharedMemoryRingBuffer] = None
        self._detector: Optional[DTMFDetector] = None
        self._visualizer: Optional[DTMFVisualizer] = None
        self._running: bool = False
        self._worker_process: Optional[mp.Process] = None
        self._result_q: Optional[mp.Queue] = None
        self._shutdown_event: threading.Event = threading.Event()

    def _setup_components(self) -> None:
        """Создать и настроить все компоненты."""
        # 1. Создаем Queue для передачи аудио в worker process
        # 20 элементов ≈ 1.3 секунды буферизации при 15.6 кадрах/сек
        self._audio_q = mp.Queue(maxsize=20)

        # 2. Создаем Queue для результатов от worker
        self._result_q = mp.Queue(maxsize=20)

        # 3. Тест аудиоустройства (pre-flight check)
        self._test_audio_device()

        # 4. Аудио-захват с отправкой в Queue
        self._audio = AudioCaptureShared(self._config, self._audio_q)

        # 5. Запускаем worker process (обход GIL!)
        config_dict = {
            "sample_rate": self._config.sample_rate,
            "chunk_size": self._config.chunk_size,
            "algorithm": self._config.algorithm,
            "input_device": self._config.input_device,
            "frequency_tolerance": self._config.frequency_tolerance,
            "energy_threshold": self._config.energy_threshold,
            "max_energy": self._config.max_energy,
            "twist_min": self._config.twist_min,
            "twist_max": self._config.twist_max,
            "peak_ratio_db": self._config.peak_ratio_db,
            "debounce_frames": self._config.debounce_frames,
            "cooldown_frames": self._config.cooldown_frames,
            "history_length": self._config.history_length,
            "fft_bins": self._config.fft_bins,
            "log_level": self._config.log_level,
        }

        self._worker_process = mp.Process(
            target=_worker_entry,
            args=(
                config_dict,
                self._audio_q,
                self._result_q,
            ),
            daemon=True,
            name="dtmf-worker",
        )
        self._worker_process.start()
        logger.info("DTMF worker process started: PID=%d", self._worker_process.pid)

        # 6. Детектор DTMF (для callback-обработки найденных символов)
        self._detector = DTMFDetector(self._config)
        self._detector.set_callback(self._on_dtmf_detected)

        # 7. Визуализатор
        self._visualizer = DTMFVisualizer(self._config)

        logger.info(
            "Components initialized: algorithm=%s, sample_rate=%d, chunk_size=%d",
            self._config.algorithm,
            self._config.sample_rate,
            self._config.chunk_size,
        )

    def _test_audio_device(self) -> None:
        """
        Тест аудиоустройства перед запуском.

        Проверяет, что устройство открывается и получает данные.
        """
        import sounddevice as sd
        import time as _time

        all_devices = sd.query_devices()

        # Определяем реальный device_id
        if self._config.input_device == -1:
            default_dev = sd.default.device
            device_id = default_dev[0] if default_dev else None
            if device_id is None or device_id == -1:
                candidates = AudioCapture._get_input_candidates()
                device_id = candidates[0][0] if candidates else None
        else:
            device_id = AudioCapture.get_real_device_index(self._config.input_device)

        if device_id is None or device_id >= len(all_devices):
            logger.warning("Cannot determine device ID for testing")
            return

        dev = all_devices[device_id]
        sample_rate = self._config.sample_rate
        blocksize = self._config.chunk_size

        logger.info("=" * 50)
        logger.info("AUDIO DEVICE TEST")
        logger.info("  Device: %s", dev["name"][:50])
        logger.info("  Device ID: %d", device_id)
        logger.info("  Sample rate: %d Hz", sample_rate)
        logger.info("  Block size: %d", blocksize)
        logger.info("  Recording for 2 seconds...")
        logger.info("  Speak into the microphone now!")
        logger.info("=" * 50)

        # Тест с подсчётом RMS
        rms_values = []
        frame_count = [0]

        def test_callback(indata, frames, time_info, status):
            frame_count[0] += 1
            if indata is not None and len(indata) > 0:
                if indata.ndim > 1:
                    ch = indata[:, 0]
                else:
                    ch = indata
                rms = float(np.sqrt(np.mean(np.square(ch.astype(np.float64)))))
                rms_values.append(rms)

        stream = None
        try:
            stream = sd.InputStream(
                device=device_id,
                samplerate=sample_rate,
                blocksize=blocksize,
                channels=1,
                callback=test_callback,
            )
            stream.start()

            # Записываем 2 секунды
            _time.sleep(2.0)

            stream.stop()
            stream.close()

            # Анализируем результаты
            logger.info("  Frames received: %d", frame_count[0])
            logger.info("  RMS data points: %d", len(rms_values))

            if rms_values:
                avg_rms = np.mean(rms_values)
                max_rms = max(rms_values)
                logger.info("  Average RMS: %.4f", avg_rms)
                logger.info("  Max RMS: %.4f", max_rms)
                logger.info("  Energy threshold: %.4f", self._config.energy_threshold)

                if max_rms > 0.01:
                    logger.info("  Status: OK - Signal detected (microphone works)")
                    logger.info(
                        "  Threshold: %.4f | Your signal: %.4f"
                        " - ready for DTMF detection",
                        self._config.energy_threshold,
                        max_rms,
                    )
                elif max_rms > 0.001:
                    logger.warning(
                        "  Status: WEAK SIGNAL - Speak louder or move mic closer"
                    )
                    logger.info(
                        "  Threshold: %.4f | Your signal: %.4f",
                        self._config.energy_threshold,
                        max_rms,
                    )
                else:
                    logger.error(
                        "  Status: NO SIGNAL - Check microphone connection!"
                    )
                    logger.error("  Try: python test_audio.py --list")
                    logger.error("  Then: python test_audio.py --device <INDEX>")
            else:
                logger.error("  Status: NO DATA - Callback may have failed")

        except Exception as e:
            logger.error("  ERROR: %s", e)
            import traceback
            logger.error(traceback.format_exc())
        finally:
            if stream:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass

        logger.info("=" * 50)

    def _on_dtmf_detected(self, symbol: str) -> None:
        """
        Callback при обнаружении DTMF-символа.

        Args:
            symbol: Обнаруженный символ (0-9, *, #, A-D).
        """
        logger.info(">>> DTMF DETECTED: '%s'", symbol)

    def _analysis_loop(self) -> None:
        """
        Главный цикл анализа (основной процесс).

        Получает результаты из worker Queue и обновляет визуализатор.
        """
        logger.info("Analysis loop started")
        last_update: float = time.perf_counter()
        update_interval: float = 0.05  # Обновление ~20 Hz
        frame_counter: int = 0
        last_stats: float = time.perf_counter()
        last_symbol: Optional[str] = None
        last_state: str = "IDLE"

        while not self._shutdown_event.is_set():
            # Переменные для последнего результата
            chunk: Optional[np.ndarray] = None
            energies: Dict[str, float] = {}
            symbol: Optional[str] = None

            try:
                # Получаем результат от worker (timeout для responsive shutdown)
                try:
                    chunk, energies, symbol = self._result_q.get(timeout=0.05)
                    frame_counter += 1

                    # Обновляем debounce-состояние через detector
                    if self._detector:
                        # Проверяем энергию для debounce
                        rms_now: float = AudioCaptureShared.compute_rms(chunk) if hasattr(AudioCaptureShared,
                                                                                          'compute_rms') else float(
                            np.sqrt(np.mean(np.square(chunk.astype(np.float64)))))

                        # Обновляем состояние debounce если символ изменился
                        if symbol != last_symbol:
                            if symbol:
                                # Симулируем detect для обновления debounce-состояния
                                self._detector.detect(chunk)
                                last_symbol = symbol
                        else:
                            last_symbol = symbol

                        last_state = self._detector.state.value if self._detector else "IDLE"

                    # Статистика каждые 5 секунд
                    now: float = time.perf_counter()
                    if now - last_stats >= 5.0:
                        stats = self._audio.get_stats() if self._audio else {}
                        logger.info(
                            "Audio: %.1fs | %d frames | %.1f fps | %d xruns | Worker: %d frames",
                            stats.get("elapsed_seconds", 0),
                            stats.get("frames", 0),
                            stats.get("fps", 0),
                            stats.get("xruns", 0),
                            frame_counter,
                        )
                        last_stats = now

                except QueueEmpty:
                    continue  # Timeout — normal, no data yet
                except Exception as exc:
                    logger.error("Error getting from result queue: %s", exc)
                    continue

                # Обновляем визуализатор не чаще update_interval
                now = time.perf_counter()
                if now - last_update >= update_interval:
                    if self._visualizer:
                        # Получаем последний чанк для осциллограммы
                        chunk_osc = self._audio.get_chunk() if self._audio else None
                        if chunk_osc is None:
                            chunk_osc = chunk  # Используем последний от worker

                        self._visualizer.update(
                            audio_data=chunk_osc,
                            energies=energies,
                            detected_symbol=symbol,
                            state_label=last_state,
                        )
                    last_update = now

            except Exception as exc:
                logger.error("Error in analysis loop: %s", exc, exc_info=True)
                time.sleep(0.1)

        logger.info("Analysis loop stopped")

    @staticmethod
    def compute_rms(data: np.ndarray) -> float:
        """Вычислить RMS сигнала (статический метод для совместимости)."""
        return float(np.sqrt(np.mean(np.square(data.astype(np.float64)))))

    def _signal_handler(self, signum, frame) -> None:  # type: ignore[no-untyped-def]
        """
        Обработчик сигналов для graceful shutdown.

        Args:
            signum: Номер сигнала.
            frame: Фрейм вызова.
        """
        sig_name = signal.Signals(signum).name
        logger.info("Received signal %s, shutting down...", sig_name)
        self.stop()

    def run(self) -> None:
        """
        Запустить полный цикл DTMF-анализа.

        Запускает аудио-захват, worker process, визуализацию и анализ.
        Блокирует поток до получения сигнала завершения.
        """
        logger.info("=" * 60)
        logger.info("DTMF Analyzer starting (multiprocessing)")
        logger.info("  Algorithm: %s", self._config.algorithm)
        logger.info("  Sample rate: %d Hz", self._config.sample_rate)
        logger.info("  Chunk size: %d", self._config.chunk_size)
        logger.info("  Energy threshold: %.4f", self._config.energy_threshold)
        logger.info("  Debounce frames: %d", self._config.debounce_frames)
        logger.info("  Cooldown frames: %d", self._config.cooldown_frames)
        logger.info("=" * 60)

        # Настраиваем обработчики сигналов
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        self._running = True
        self._shutdown_event.clear()

        try:
            # Создаем компоненты
            self._setup_components()

            # Запускаем визуализацию
            if self._visualizer:
                self._visualizer.start()

            # Запускаем аудио-захват
            if self._audio:
                self._audio.start()
                logger.info("Audio capture started")

            # Запускаем анализ в отдельном потоке
            analysis_thread = threading.Thread(
                target=self._analysis_loop,
                daemon=True,
                name="dtmf-analysis",
            )
            analysis_thread.start()

            # Ждём завершения (основной поток)
            logger.info("DTMF Analyzer running. Press Ctrl+C to stop.")
            logger.info(
                "Speak into the microphone or play DTMF tones. "
                "Watch the matplotlib window for results."
            )
            while self._running and not self._shutdown_event.is_set():
                self._shutdown_event.wait(timeout=0.05)
                # Обработка GUI событий
                if self._visualizer and self._visualizer._fig:
                    self._visualizer._fig.canvas.draw()
                    self._visualizer._fig.canvas.flush_events()

            # Проверить, почему остановилось
            if not self._running and not self._shutdown_event.is_set():
                stats = self._audio.get_stats() if self._audio else {}
                logger.error("=" * 60)
                logger.error("DTMF Analyzer stopped unexpectedly!")
                logger.error("  Audio duration: %.1f seconds",
                             stats.get("elapsed_seconds", 0))
                logger.error("  Audio frames: %d",
                             stats.get("frames", 0))
                logger.error("  Xruns: %d",
                             stats.get("xruns", 0))
                logger.error("  Check the diagnostic messages above")
                logger.error("  for possible causes and fixes.")
                logger.error("=" * 60)

        except Exception as exc:
            logger.error("Fatal error: %s", exc, exc_info=True)
        finally:
            self.stop()

    def stop(self) -> None:
        """Остановить все компоненты и освободить ресурсы."""
        if not self._running:
            return

        logger.info("Stopping DTMF Analyzer...")
        self._running = False
        self._shutdown_event.set()

        # Останавливаем worker process
        if self._worker_process and self._worker_process.is_alive():
            logger.info("Terminating worker process...")
            self._worker_process.terminate()
            self._worker_process.join(timeout=2.0)
            if self._worker_process.is_alive():
                logger.warning("Worker process did not terminate, killing...")
                self._worker_process.kill()
                self._worker_process.join(timeout=1.0)

        # Закрываем Queue
        if self._result_q:
            try:
                self._result_q.close()
            except Exception:
                pass
        if self._audio_q:
            try:
                self._audio_q.close()
            except Exception:
                pass

        # Останавливаем компоненты
        if self._visualizer:
            self._visualizer.stop()
        if self._audio:
            self._audio.stop()

        logger.info("DTMF Analyzer stopped")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    """
    Парсинг аргументов командной строки.

    Returns:
        Namespace с аргументами.
    """
    parser = argparse.ArgumentParser(
        description="DTMF Analyzer — Real-time Dual-Tone Multi-Frequency Detection",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--algorithm",
        choices=["goertzel", "goertzel_vec", "fft"],
        default="goertzel_vec",
        help="Algorithm for DTMF detection (goertzel_vec uses multiprocessing)",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        choices=[8000, 16000],
        default=8000,
        help="Sample rate in Hz",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        choices=[512, 1024, 2048, 4096],
        default=1024,
        help="Audio chunk size (samples)",
    )
    parser.add_argument(
        "--host-api",
        choices=["WASAPI", "ASIO", "CoreAudio", "DirectSound", "MME", "WaveIn"],
        default=None,
        help="Force specific host API (for troubleshooting)",
    )
    parser.add_argument(
        "--list-devices",
        action="store_true",
        help="List available audio devices and exit",
    )
    parser.add_argument(
        "--input-device",
        type=int,
        default=-1,
        help="Audio input device index (-1 = default)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Energy threshold (RMS) for noise gating",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level",
    )
    return parser.parse_args()


def _select_input_device() -> int:
    """
    Интерактивный выбор входного аудиоустройства.

    Returns:
        Display-индекс устройства (0, 1, 2, ...).
    """
    AudioCapture.list_devices()
    try:
        choice = input("Enter device display index (or -1 for default): ").strip()
        return int(choice)
    except (ValueError, EOFError):
        return -1


def main() -> None:
    """Точка входа в приложение."""
    args = parse_args()

    # Показать список устройств и выйти
    if args.list_devices:
        AudioCapture.list_devices()
        sys.exit(0)

    # Интерактивный выбор устройства если не задано явно
    input_device = args.input_device
    if input_device == -1 and not sys.stdin.isatty():
        # Если stdin не терминал (например, piped input), используем default
        input_device = -1
    elif input_device == -1:
        input_device = _select_input_device()

    # Настраиваем логирование
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    # Создаём конфигурацию из аргументов CLI
    config = Config(
        sample_rate=args.sample_rate,
        chunk_size=args.chunk_size,
        algorithm=args.algorithm,
        input_device=input_device,
    )

    # Переопределяем порог если задан
    if args.threshold is not None:
        object.__setattr__(config, "energy_threshold", args.threshold)

    # Запускаем анализатор
    analyzer = DTMFAnalyzer(config)
    analyzer.run()


if __name__ == "__main__":
    main()
