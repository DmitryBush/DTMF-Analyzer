"""
Оркестрация DTMF-Analyzer.

Режимы:
  * реального времени  : python main.py --algorithm fft --sample-rate 8000
  * файловый           : python main.py --file signals/dtmf_all.wav --step 256
  * однократный захват : python main.py --once --save-report
  * генерация сигналов : python main.py --gen "123A" --play
                         python main.py --gen-sine 1000 --out signals/sine.wav
                         python main.py --gen-all

Зависимости: numpy, matplotlib, sounddevice (+ опционально numba) — как и раньше.
"""
from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
import time
from typing import List, Optional, Tuple

import numpy as np

import dtmf_encoder
from analysis_view import AnalysisView
from audio_capture import AudioCapture
from config import Config
from dtmf_decoder import DTMFDetector
from file_source import FileSource, get_wav_sample_rate
from single_shot import SingleShotController
from visualizer import DTMFVisualizer

logger: logging.Logger = logging.getLogger("dtmf.main")


class DTMFAnalyzer:
    """Захват аудио -> детектор -> визуализация, с graceful shutdown."""

    def __init__(self, config: Config, file_path: Optional[str] = None,
                 realtime_factor: float = 1.0, step: Optional[int] = None,
                 no_gui: bool = False) -> None:
        self._config = config
        self._file_path = file_path
        self._realtime_factor = realtime_factor
        self._step = step
        self._file_mode = file_path is not None
        self._audio = None
        self._detector: Optional[DTMFDetector] = None
        self._visualizer: Optional[DTMFVisualizer] = None
        self._running = False
        self._analysis_thread: Optional[threading.Thread] = None
        self._shutdown_event = threading.Event()
        self._no_gui = no_gui
        self._detected_symbols: List[Tuple[float, str]] = []
        self._frame_counter = 0

    # ---------------- инициализация ----------------
    def _setup_components(self) -> None:
        if self._file_mode:
            logger.info("File mode: %s", self._file_path)
            self._audio = FileSource(self._file_path, self._config,
                                     realtime_factor=self._realtime_factor, step=self._step)
            logger.info("Загружен файл: %.2f с @ %d Гц",
                        self._audio.duration_seconds, self._audio.sample_rate)
        else:
            self._audio = AudioCapture(self._config)
            self._test_audio_device()
        self._detector = DTMFDetector(self._config)
        self._detector.set_callback(self._on_dtmf_detected)
        self._visualizer = None if self._no_gui else DTMFVisualizer(self._config)
        if self._no_gui:
            logger.info("Headless mode: визуализация отключена")

    def _on_dtmf_detected(self, symbol: str) -> None:
        logger.info(">>> DTMF обнаружен: '%s'", symbol)
        if self._file_mode:
            step = self._step or self._config.chunk_size
            self._detected_symbols.append((self._frame_counter * step / self._config.sample_rate,
                                           symbol))

    def _test_audio_device(self) -> None:
        """Короткая проверка микрофона (2 с) с замером RMS."""
        import sounddevice as sd
        try:
            devices = sd.query_devices()
            if self._config.input_device == -1:
                default = sd.default.device
                device_id = default[0] if default else None
                if device_id is None or device_id == -1:
                    candidates = AudioCapture._get_input_candidates()
                    device_id = candidates[0][0] if candidates else None
            else:
                device_id = AudioCapture.get_real_device_index(self._config.input_device)
            if device_id is None or not (0 <= device_id < len(devices)):
                logger.warning("Не удалось определить устройство для теста")
                return
            logger.info("Тест устройства: %s (id=%d, %d Гц, block=%d)",
                        devices[device_id]["name"][:50], device_id,
                        self._config.sample_rate, self._config.chunk_size)
            values: List[float] = []

            def _cb(indata, frames, time_info, status) -> None:
                if indata is not None and len(indata):
                    ch = indata[:, 0] if indata.ndim > 1 else indata
                    values.append(float(np.sqrt(np.mean(np.square(ch)))))

            with sd.InputStream(device=device_id, samplerate=self._config.sample_rate,
                                blocksize=self._config.chunk_size, channels=1, callback=_cb):
                time.sleep(2.0)
            if not values:
                logger.error("Нет данных с микрофона (callback не вызывался)")
            elif max(values) > 0.01:
                logger.info("Микрофон OK: max RMS=%.4f (порог %.4f)",
                            max(values), self._config.energy_threshold)
            elif max(values) > 0.001:
                logger.warning("Слабый сигнал: max RMS=%.4f — прибавьте усиление", max(values))
            else:
                logger.error("Сигнала нет: max RMS=%.5f — проверьте микрофон", max(values))
        except Exception as exc:
            logger.error("Ошибка теста аудиоустройства: %s", exc)

    # ---------------- основной цикл ----------------
    def _analysis_loop(self) -> None:
        logger.info("Analysis loop started")
        last_update = last_stats = time.perf_counter()
        self._frame_counter = 0
        while not self._shutdown_event.is_set():
            try:
                if not self._file_mode and self._audio and not self._audio._running:
                    logger.warning("Аудиопоток остановлен, перезапуск...")
                    if not self._audio.restart():
                        logger.error("Не удалось перезапустить аудиопоток")
                        break
                chunk = self._audio.get_chunk() if self._audio else None
                if chunk is None:
                    if self._file_mode:
                        logger.info("Файл обработан полностью (EOF)")
                        break
                    time.sleep(0.001)
                    continue
                self._frame_counter += 1
                symbol = self._detector.detect(chunk) if self._detector else None
                now = time.perf_counter()
                if self._visualizer is not None and now - last_update >= 0.05:
                    self._visualizer.update(
                        audio_data=chunk,
                        energies=self._detector.last_energies if self._detector else {},
                        detected_symbol=symbol,
                        state_label=self._detector.state.value if self._detector else "IDLE",
                    )
                    last_update = now
                if now - last_stats >= 5.0:
                    if self._file_mode:
                        logger.info("Файл: %.1f%% | кадров %d | найдено %d",
                                    self._audio.progress * 100, self._frame_counter,
                                    len(self._detected_symbols))
                    else:
                        stats = self._audio.get_stats() if self._audio else {}
                        logger.info("Аудио: %.1f с | кадров %d | %.1f fps",
                                    stats.get("elapsed_seconds", 0), stats.get("frames", 0),
                                    stats.get("fps", 0))
                    last_stats = now
            except Exception as exc:
                logger.error("Ошибка в цикле анализа: %s", exc)
                time.sleep(0.1)
        self._shutdown_event.set()

    def _signal_handler(self, signum, frame) -> None:
        logger.info("Сигнал %s, завершение...", signal.Signals(signum).name)
        self.stop()

    def run(self) -> None:
        logger.info("=" * 60)
        logger.info("DTMF Analyzer: алгоритм=%s, fs=%d Гц, N=%d (N·T=%.1f мс, Δf=%.2f Гц)",
                    self._config.algorithm, self._config.sample_rate,
                    self._config.chunk_size, self._config.frame_ms, self._config.df)
        logger.info("=" * 60)
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
        self._running = True
        self._shutdown_event.clear()
        try:
            self._setup_components()
            if self._audio:
                self._audio.start()
            if self._visualizer is not None:
                self._visualizer.start()
            self._analysis_thread = threading.Thread(target=self._analysis_loop,
                                                     daemon=True, name="dtmf-analysis")
            self._analysis_thread.start()
            while self._running and not self._shutdown_event.is_set():
                self._shutdown_event.wait(timeout=0.05)
                if self._visualizer is not None and self._visualizer._fig is not None:
                    self._visualizer._fig.canvas.flush_events()
            if self._analysis_thread and self._analysis_thread.is_alive():
                self._analysis_thread.join(timeout=2.0)
            if self._file_mode:
                self._show_final_results()
        except Exception as exc:
            logger.error("Fatal error: %s", exc, exc_info=True)
        finally:
            self.stop()

    def _show_final_results(self) -> None:
        print("\n" + "=" * 60)
        print("Обнаруженные DTMF-символы:")
        if self._detected_symbols:
            for t, sym in self._detected_symbols:
                print(f"  [{t:8.3f} s] '{sym}'")
            print("=" * 60)
            print("Последовательность: " + "".join(s for _, s in self._detected_symbols))
        else:
            print("  Ничего не обнаружено.")
        print("=" * 60)
        if self._visualizer is not None and self._audio is not None:
            try:
                self._visualizer.finalize(self._audio.audio_data, self._detected_symbols,
                                          self._config.sample_rate)
            except Exception as exc:
                logger.error("Ошибка финального графика: %s", exc, exc_info=True)

    def stop(self) -> None:
        if not self._running:
            return
        logger.info("Остановка...")
        self._running = False
        self._shutdown_event.set()
        if self._analysis_thread and self._analysis_thread.is_alive():
            self._analysis_thread.join(timeout=2.0)
        if self._visualizer:
            self._visualizer.stop()
        if self._audio:
            self._audio.stop()
        logger.info("DTMF Analyzer остановлен")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="DTMF Analyzer — детектор и кодер DTMF",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--file", type=str, default=None, help="Анализ WAV вместо микрофона")
    p.add_argument("--report", action="store_true",
                   help="Файловый режим: отчёт AnalysisView по каждому символу вместо живого графика")
    p.add_argument("--realtime-factor", type=float, default=1.0)
    p.add_argument("--step", type=int, default=None, help="Шаг между кадрами (перекрытие)")
    p.add_argument("--no-gui", action="store_true", help="Без окна matplotlib")
    p.add_argument("--pi", action="store_true", help="Профиль Raspberry Pi")
    p.add_argument("--algorithm", choices=["goertzel", "fft"], default="fft")
    p.add_argument("--sample-rate", type=int, choices=[8000, 16000], default=8000)
    p.add_argument("--chunk-size", type=int, choices=[512, 1024, 2048, 4096], default=1024)
    p.add_argument("--host-api", choices=["WASAPI", "ASIO", "CoreAudio", "DirectSound",
                                          "MME", "WaveIn"], default=None)
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--input-device", type=int, default=-1)
    p.add_argument("--threshold", type=float, default=None, help="Порог RMS")
    p.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    p.add_argument("--frame-select", choices=["best", "last"], default="best",
                   help="Как выбрать аналитический кадр внутри контекста")
    p.add_argument("--no-freq-check", action="store_true",
                   help="Отключить проверку допуска частоты ±1.5 %%")
    p.add_argument("--overview-ms", type=float, default=300.0,
                   help="Окно обзора вокруг кадра на 1-м графике, мс")
    p.add_argument("--zoom-ms", type=float, default=10.0,
                   help="Сколько мс показывать крупным планом на 2-м графике")
    # однократный захват
    p.add_argument("--once", action="store_true", help="Захват первого символа + отчёт")
    p.add_argument("--trigger", choices=["dtmf", "manual", "level"], default="dtmf")
    p.add_argument("--timeout", type=float, default=30.0)
    p.add_argument("--save-report", action="store_true")
    p.add_argument("--report-dir", type=str, default="reports")
    # кодер / генератор
    p.add_argument("--gen", type=str, default=None, help="Сгенерировать последовательность, напр. '123A'")
    p.add_argument("--gen-sine", type=float, default=None, help="Сгенерировать синус, Гц")
    p.add_argument("--gen-all", action="store_true", help="Полный набор тестовых WAV")
    p.add_argument("--tone-ms", type=float, default=300.0)
    p.add_argument("--pause-ms", type=float, default=200.0)
    p.add_argument("--amp", type=float, default=0.25, help="Амплитуда КАЖДОГО тона")
    p.add_argument("--twist-db", type=float, default=0.0)
    p.add_argument("--dur", type=float, default=0.5, help="Длительность синуса, с")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--out-dir", type=str, default="signals")
    p.add_argument("--play", action="store_true", help="Проиграть сгенерированное в динамик")
    p.add_argument("--output-device", type=int, default=None)
    return p.parse_args()


def _select_input_device() -> int:
    AudioCapture.list_devices()
    try:
        return int(input("Enter device display index (or -1 for default): ").strip())
    except (ValueError, EOFError):
        return -1


def _generate(args: argparse.Namespace) -> None:
    """Режим кодера: сгенерировать WAV (и, опционально, проиграть)."""
    fs = args.sample_rate
    if args.gen_all:
        dtmf_encoder.build_test_set(args.out_dir, fs, args.tone_ms, args.pause_ms, args.amp)
        print(f"Набор сигналов сохранён в '{args.out_dir}'", file=sys.stderr)
        return
    if args.gen_sine is not None:
        x = dtmf_encoder.sine(args.gen_sine, args.dur, max(args.amp, 0.5), fs)
        path = args.out or os.path.join(args.out_dir, f"sine_{int(args.gen_sine)}.wav")
    else:
        x = dtmf_encoder.sequence(list(args.gen), args.tone_ms, args.pause_ms,
                                  args.amp, fs, twist_db=args.twist_db)
        path = args.out or os.path.join(args.out_dir, "dtmf_seq.wav")
    dtmf_encoder.write_wav(path, x, fs)
    print(f"Saved: {path} ({len(x) / fs:.2f} s, peak {np.max(np.abs(x)):.3f})", file=sys.stderr)
    if args.play:
        dtmf_encoder.play(x, fs, args.output_device)


def _run_once(config: Config) -> None:
    """Однократный захват с циклом: R — перезахват, S — сохранить, Q — выход."""
    audio = AudioCapture(config)
    audio.start()
    detector = DTMFDetector(config)
    controller = SingleShotController(config, audio, detector)
    try:
        while True:
            symbol = controller.run()
            frame = controller.analysis_frame
            if symbol is None or frame is None:
                print("DTMF не обнаружен за отведённое время.", file=sys.stderr)
                break
            view = AnalysisView(config, controller.captured_context, frame,
                                controller.captured_meta or {},
                                device_name=controller.device_name,
                                frame_offset=controller.frame_offset)
            view.show()
            if config.save_report:
                print(f"Report saved to: {view.save_report(config.report_dir)}", file=sys.stderr)
            key = view.wait_for_key(save_dir=config.report_dir)
            for path in view.saved_paths:
                print(f"Report saved to: {path}", file=sys.stderr)
            print(f"Detected symbol: '{symbol}' | кадр {controller.frame_offset}"
                  f"..{controller.frame_offset + len(frame)}", file=sys.stderr)
            view.close()
            if key in ("r", "R"):
                controller.rearm()
                continue
            break
    finally:
        audio.stop()


def main() -> None:
    args = parse_args()
    logging.getLogger().setLevel(getattr(logging, args.log_level))
    if args.list_devices:
        AudioCapture.list_devices()
        sys.exit(0)
    if args.gen or args.gen_sine is not None or args.gen_all:
        _generate(args)
        return
    # ↓ ДОБАВИТЬ: файловый режим с новым отчётом делегируем analyze_file.py
    if args.file and args.report:
        from analyze_file import main as analyze_file_main
        argv = [args.file,
                "--algorithm", args.algorithm,
                "--chunk-size", str(args.chunk_size),
                "--log-level", args.log_level]
        if args.step:
            argv += ["--step", str(args.step)]
        if args.threshold is not None:
            argv += ["--threshold", str(args.threshold)]
        if args.no_gui:
            argv += ["--no-gui"]
        if args.pi:
            argv += ["--pi"]
        if args.save_report:
            argv += ["--save-all"]
        sys.exit(analyze_file_main(argv))

    sample_rate = args.sample_rate
    if args.file:
        try:
            file_sr = get_wav_sample_rate(args.file)
        except (FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            sys.exit(1)
        if file_sr != args.sample_rate:
            print(f"WARNING: частота файла {file_sr} Гц, использую её вместо {args.sample_rate} Гц.",
                  file=sys.stderr)
        sample_rate = file_sr

    input_device = args.input_device
    if not args.file and input_device == -1 and sys.stdin.isatty():
        input_device = _select_input_device()

    config = Config(sample_rate=sample_rate, chunk_size=args.chunk_size,
                    algorithm=args.algorithm, input_device=input_device)
    if args.threshold is not None:
        object.__setattr__(config, "energy_threshold", args.threshold)
    object.__setattr__(config, "frame_select", args.frame_select)
    object.__setattr__(config, "overview_ms", args.overview_ms)  # ← добавить
    object.__setattr__(config, "zoom_ms", args.zoom_ms)  # ← добавить
    if args.no_freq_check:
        object.__setattr__(config, "check_frequency", False)
    if args.pi:
        object.__setattr__(config, "viz_update_ms", 100)
        object.__setattr__(config, "viz_figsize", (6.0, 4.0))
        object.__setattr__(config, "viz_dpi", 80)
        object.__setattr__(config, "window_figsize", (8.0, 4.5))
        object.__setattr__(config, "report_dpi", 80)
        print("[--pi] Облегчённая визуализация", file=sys.stderr)

    if args.once:
        if args.file:
            print("ERROR: --once работает только с микрофоном (без --file).", file=sys.stderr)
            sys.exit(1)
        object.__setattr__(config, "once_mode", True)
        object.__setattr__(config, "trigger", args.trigger)
        object.__setattr__(config, "capture_timeout", args.timeout)
        object.__setattr__(config, "save_report", args.save_report)
        object.__setattr__(config, "report_dir", args.report_dir)
        _run_once(config)
        return

    DTMFAnalyzer(config, file_path=args.file, realtime_factor=args.realtime_factor,
                 step=args.step, no_gui=args.no_gui).run()


if __name__ == "__main__":
    main()