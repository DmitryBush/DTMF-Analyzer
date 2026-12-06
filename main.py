"""
Главный модуль оркестрации DTMF-анализатора.

Запускает три потока:
1. Захват аудио (sounddevice callback)
2. Анализ DTMF (циклический опрос ring buffer)
3. Визуализация (matplotlib FuncAnimation)

Обеспечивает graceful shutdown при SIGINT/SIGTERM.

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

from analysis_view import AnalysisView
from audio_capture import AudioCapture
from config import Config
from dtmf_decoder import DTMFDetector
from file_source import FileSource, get_wav_sample_rate
from single_shot import SingleShotController
from visualizer import DTMFVisualizer

logger: logging.Logger = logging.getLogger("dtmf.main")


class DTMFAnalyzer:
    """
    Оркестратор DTMF-анализа в реальном времени.

    Управляет жизненным циклом аудио-захвата, анализом и визуализацией.
    Обеспечивает корректное завершение работы по сигналу.

    Пример:
        >>> config = Config()
        >>> analyzer = DTMFAnalyzer(config)
        >>> analyzer.run()
    """

    def __init__(
            self,
            config: Config,
            file_path: Optional[str] = None,
            realtime_factor: float = 1.0,
            step: Optional[int] = None,
            no_gui: bool = False,
    ) -> None:
        self._config: Config = config
        self._file_path = file_path
        self._realtime_factor = realtime_factor
        self._step = step
        self._file_mode: bool = file_path is not None

        self._audio = None
        self._detector = None
        self._visualizer = None
        self._running = False
        self._analysis_thread = None
        self._shutdown_event = threading.Event()
        self._no_gui: bool = no_gui

        self._detected_symbols: list[tuple[float, str]] = []
        self._frame_counter: int = 0

    def _setup_components(self) -> None:
        if self._file_mode:
            logger.info("File mode: %s", self._file_path)
            self._audio = FileSource(
                self._file_path,
                self._config,
                realtime_factor=self._realtime_factor,
                step=self._step,
            )
            logger.info(
                "Загружен файл: %.2fs @ %d Hz",
                self._audio.duration_seconds,
                self._audio.sample_rate,
            )
        else:
            self._audio = AudioCapture(self._config)
            self._test_audio_device()

        self._detector = DTMFDetector(self._config)
        self._detector.set_callback(self._on_dtmf_detected)
        if not self._no_gui:
            self._visualizer = DTMFVisualizer(self._config)
        else:
            self._visualizer = None
            logger.info("Headless mode: visualizer disabled")

        logger.debug(
            "Components initialized: algorithm=%s, sample_rate=%d, chunk_size=%d",
            self._config.algorithm,
            self._config.sample_rate,
            self._config.chunk_size,
        )

    def _on_dtmf_detected(self, symbol: str) -> None:
        logger.info(">>> DTMF сигнал обнаружен! - '%s'", symbol)
        if self._file_mode:
            step = self._audio._step if self._audio else self._config.chunk_size
            time_sec = (self._frame_counter * step) / self._config.sample_rate
            self._detected_symbols.append((time_sec, symbol))

    def _test_audio_device(self) -> None:
        """
        Тест аудиоустройства перед запуском.

        Проверяет, что устройство открываются и получает данные.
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
        logger.info("Тест аудиоустройств")
        logger.info("  Устройство: %s", dev["name"][:50])
        logger.info("  ID устройства: %d", device_id)
        logger.info("  Частота дискретезации: %d Hz", sample_rate)
        logger.info("  Block size: %d", blocksize)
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
                rms = float(np.sqrt(np.mean(np.square(ch.astype(np.float32)))))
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
            logger.debug("  Frames received: %d", frame_count[0])
            logger.debug("  RMS data points: %d", len(rms_values))

            if rms_values:
                avg_rms = np.mean(rms_values)
                max_rms = max(rms_values)
                logger.debug("  Average RMS: %.4f", avg_rms)
                logger.debug("  Max RMS: %.4f", max_rms)
                logger.debug("  Energy threshold: %.4f", self._config.energy_threshold)

                if max_rms > 0.01:
                    logger.debug("  Status: OK - Signal detected (microphone works)")
                    logger.debug(
                        "  Threshold: %.4f | Your signal: %.4f"
                        " - ready for DTMF detection",
                        self._config.energy_threshold,
                        max_rms,
                    )
                elif max_rms > 0.001:
                    logger.warning(
                        "  Status: WEAK SIGNAL - Speak louder or move mic closer"
                    )
                    logger.debug(
                        "  Threshold: %.4f | Your signal: %.4f",
                        self._config.energy_threshold,
                        max_rms,
                    )
                else:
                    logger.error(
                        "  Status: NO SIGNAL - Check microphone connection!"
                    )
                    logger.error(
                        "  Try: python test_audio.py --list"
                    )
                    logger.error(
                        "  Then: python test_audio.py --device <INDEX>"
                    )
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
                except:
                    pass

        logger.info("=" * 50)

    def _analysis_loop(self) -> None:
        logger.info("Analysis loop started")
        last_update = time.perf_counter()
        update_interval = 0.05
        self._frame_counter = 0
        last_stats = time.perf_counter()

        while not self._shutdown_event.is_set():
            try:
                # Realtime: проверка живости потока (только не в файловом режиме)
                if not self._file_mode and self._audio and not self._audio._running:
                    logger.warning("Audio stream stopped, attempting restart...")
                    if self._audio.restart():
                        logger.info("Audio stream restarted successfully")
                    else:
                        logger.error("Failed to restart audio stream")
                        break

                chunk = self._audio.get_chunk() if self._audio else None
                if chunk is None:
                    if self._file_mode:
                        logger.info("File analysis complete (EOF)")
                        break
                    time.sleep(0.001)
                    continue

                self._frame_counter += 1
                symbol = self._detector.detect(chunk) if self._detector else None

                now = time.perf_counter()
                if now - last_update >= update_interval and self._visualizer is not None:
                    energies = self._detector.last_energies if self._detector else {}
                    self._visualizer.update(
                        audio_data=chunk,
                        energies=energies,
                        detected_symbol=symbol,
                        state_label=self._detector.state.value if self._detector else "IDLE",
                    )
                    last_update = now

                # Периодическая статистика
                now = time.perf_counter()
                if now - last_stats >= 5.0:
                    if self._file_mode:
                        logger.info(
                            "File: %.1f%% | %d frames | %d detected",
                            self._audio.progress * 100,
                            self._frame_counter,
                            len(self._detected_symbols),
                        )
                    else:
                        stats = self._audio.get_stats() if self._audio else {}
                        logger.info(
                            "Аудио: %.1fs | %d кадров | %.1f fps",
                            stats.get("elapsed_seconds", 0),
                            stats.get("frames", 0),
                            stats.get("fps", 0),
                        )
                    last_stats = now

            except Exception as exc:
                logger.error("Error in analysis loop: %s", exc)
                time.sleep(0.1)

        self._shutdown_event.set()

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

        Запускает аудио-захват, визуализацию и анализ.
        Блокирует поток до получения сигнала завершения.
        """
        logger.info("=" * 60)
        logger.info("DTMF Analyzer starting")
        logger.info("  Алгоритм: %s", self._config.algorithm)
        logger.info("  Частота дискретизации: %d Hz", self._config.sample_rate)
        logger.info("=" * 60)

        # Настраиваем обработчики сигналов
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

        self._running = True
        self._shutdown_event.clear()

        try:
            self._setup_components()

            if self._audio:
                self._audio.start()  # <-- NEW: явный старт

            if self._visualizer is not None:
                self._visualizer.start()

            self._analysis_thread = threading.Thread(
                target=self._analysis_loop,
                daemon=True,
                name="dtmf-analysis",
            )
            self._analysis_thread.start()

            logger.debug("DTMF Analyzer запущен")
            while self._running and not self._shutdown_event.is_set():
                self._shutdown_event.wait(timeout=0.05)
                if (self._visualizer is not None
                        and self._visualizer._fig is not None):
                    self._visualizer._fig.canvas.flush_events()

            if not self._running and not self._shutdown_event.is_set():
                stats = self._audio.get_stats() if self._audio else {}
                logger.error("DTMF Analyzer stopped unexpectedly! stats=%s", stats)

            # NEW: дождаться анализа и показать финальный отчёт
            if self._analysis_thread and self._analysis_thread.is_alive():
                self._analysis_thread.join(timeout=2.0)

            if self._file_mode:
                self._show_final_results()

        except Exception as exc:
            logger.error("Fatal error: %s", exc, exc_info=True)
        finally:
            self.stop()

    def _show_final_results(self) -> None:
        """Печать последовательности и показ финального статического графика."""
        print("\n" + "=" * 60)
        print("Обнаружен DTMF сигнал:")
        print("=" * 60)
        if self._detected_symbols:
            for time_sec, symbol in self._detected_symbols:
                print(f"  [{time_sec:8.3f}s] '{symbol}'")
            sequence = "".join(s for _, s in self._detected_symbols)
            print("=" * 60)
            print(f"Последовательность: {sequence}")
        else:
            print("  Не обнаружено DTMF сигналов.")
        print("=" * 60)

        if self._visualizer is not None and self._audio is not None:
            try:
                self._visualizer.finalize(
                    self._audio.audio_data,
                    self._detected_symbols,
                    self._config.sample_rate,
                )
            except Exception as exc:
                logger.error("Error finalizing visualizer: %s", exc, exc_info=True)

    def stop(self) -> None:
        """Остановить все компоненты и освободить ресурсы."""
        if not self._running:
            return

        logger.info("Stopping DTMF Analyzer...")
        self._running = False
        self._shutdown_event.set()

        # Ждём поток анализа
        if self._analysis_thread and self._analysis_thread.is_alive():
            self._analysis_thread.join(timeout=2.0)

        # Останавливаем компоненты
        if self._visualizer:
            self._visualizer.stop()
        if self._audio:
            self._audio.stop()

        logger.info("DTMF Analyzer остановлен")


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
        "--file",
        type=str,
        default=None,
        help="Analyze WAV file instead of microphone",
    )

    parser.add_argument(
        "--realtime-factor",
        type=float,
        default=1.0,
        help="File playback speed: 1.0=realtime, 0=max speed, >1 faster",
    )

    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Headless mode: no matplotlib window (for Raspberry Pi without display)",
    )
    parser.add_argument(
        "--pi",
        action="store_true",
        help="Raspberry Pi profile: slower viz, smaller figure, lower DPI",
    )

    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="Step between chunks (default: chunk-size). "
             "Use smaller step (e.g. 256) for short DTMF tones.",
    )
    parser.add_argument(
        "--algorithm",
        choices=["goertzel", "fft"],
        default="goertzel",
        help="Algorithm for DTMF detection",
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

    # --- Однократный захват (--once) ---
    parser.add_argument(
        "--once",
        action="store_true",
        help="Single-shot mode: capture first DTMF symbol and show detailed report",
    )
    parser.add_argument(
        "--trigger",
        choices=["dtmf", "manual", "level"],
        default="dtmf",
        help="Capture trigger: 'dtmf' (first DTMF), 'level' (RMS > threshold), 'manual' (key press)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Max listening time in single-shot mode (seconds)",
    )
    parser.add_argument(
        "--save-report",
        action="store_true",
        help="Save report (PNG + WAV + JSON) in single-shot mode",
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

#Примеры использования
# Прогон в реальном времени с графиками
#python main.py --file test_dtmf.wav

# Максимальная скорость (для отладки)
#python main.py --file test_dtmf.wav --realtime-factor 0

# С перекрытием окон (важно для коротких тонов < ~200 мс)
#python main.py --file test_dtmf.wav --step 256

# С пониженным порогом (если запись тихая)
#python main.py --file quiet.wav --threshold 0.02

def main() -> None:
    args = parse_args()

    if args.list_devices:
        AudioCapture.list_devices()
        sys.exit(0)

    # В файловом режиме sample_rate должен совпадать с файлом
    sample_rate = args.sample_rate
    if args.file:
        try:
            file_sr = get_wav_sample_rate(args.file)
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(1)
        if file_sr != args.sample_rate:
            print(
                f"WARNING: file sample rate is {file_sr} Hz, "
                f"using it instead of requested {args.sample_rate} Hz.",
                file=sys.stderr,
            )
        sample_rate = file_sr

    # Интерактивный выбор устройства только в realtime-режиме
    input_device = args.input_device
    if not args.file and input_device == -1 and sys.stdin.isatty():
        input_device = _select_input_device()

    logging.getLogger().setLevel(getattr(logging, args.log_level))

    config = Config(
        sample_rate=sample_rate,
        chunk_size=args.chunk_size,
        algorithm=args.algorithm,
        input_device=input_device,
    )
    if args.threshold is not None:
        object.__setattr__(config, "energy_threshold", args.threshold)

    if args.pi:
        # RPi: снижаем нагрузку на визуализацию
        object.__setattr__(config, "viz_update_ms", 100)
        object.__setattr__(config, "viz_figsize", (6.0, 4.0))
        object.__setattr__(config, "viz_dpi", 80)
        print("[--pi] Visualizer: 10 FPS, 6x4\", 80 DPI", file=sys.stderr)

    # --- Однократный захват ---
    if args.once:
        if args.file:
            print("ERROR: --once mode requires microphone only. Use without --file.",
                  file=sys.stderr)
            sys.exit(1)

        # Применяем новые поля Config
        object.__setattr__(config, "once_mode", True)
        object.__setattr__(config, "trigger", args.trigger)
        object.__setattr__(config, "capture_timeout", args.timeout)
        object.__setattr__(config, "save_report", args.save_report)
        object.__setattr__(config, "report_dir", "reports")

        # Создаём аудио-захват
        audio_capture = AudioCapture(config)
        audio_capture.start()

        # Создаём детектор
        detector = DTMFDetector(config)

        # Запускаем контроллер однократного захвата
        controller = SingleShotController(config, audio_capture, detector)
        symbol = controller.run()

        if symbol is not None and controller.captured_frame is not None:
            # Показываем отчёт
            view = AnalysisView(
                cfg=config,
                context_data=controller.captured_frame,
                frame_data=controller.captured_frame[-config.chunk_size:],
                meta=controller.captured_meta or {},
                device_name=audio_capture._config.input_device or "default",
            )
            view.show()

            # Ожидание клавиши
            key = view.wait_for_key()
            if key in ('s', 'S'):
                saved_path = view.save_report(config.report_dir)
                print(f"Report saved to: {saved_path}", file=sys.stderr)
            elif key in ('r', 'R'):
                # Перезахват
                controller.rearm()
                new_symbol = controller.run()
                if new_symbol is not None and controller.captured_frame is not None:
                    view = AnalysisView(
                        cfg=config,
                        context_data=controller.captured_frame,
                        frame_data=controller.captured_frame[-config.chunk_size:],
                        meta=controller.captured_meta or {},
                        device_name=audio_capture._config.input_device or "default",
                    )
                    view.show()
                    key2 = view.wait_for_key()
                    if key2 in ('s', 'S'):
                        saved_path = view.save_report(config.report_dir)
                        print(f"Report saved to: {saved_path}", file=sys.stderr)
            print(f"\nDetected symbol: '{symbol}'", file=sys.stderr)
        else:
            print("No DTMF symbol detected within timeout.", file=sys.stderr)

        audio_capture.stop()
        return

    # --- Обычный режим ---
    analyzer = DTMFAnalyzer(
        config,
        file_path=args.file,
        realtime_factor=args.realtime_factor,
        step=args.step,
    )
    analyzer.run()


if __name__ == "__main__":
    main()
