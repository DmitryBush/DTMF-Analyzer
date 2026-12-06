#!/usr/bin/env python3
"""
Анализ WAV-файла: распознавание DTMF + отчёт AnalysisView по каждому символу.

Вместо старого «живого» графика (DTMFVisualizer) здесь тот же отчёт, что и
в режиме --once: 4 отдельных окна (сигнал / отсчёты / спектр / двусторонний
спектр). Клавиши в любом окне:
    R — следующий символ, S — сохранить и перейти к следующему, Q/Esc — выход.

Примеры:
    python analyze_file.py signals/dtmf_all.wav
    python analyze_file.py signals/dtmf_all.wav --save-all --no-gui   # все отчёты в PNG
    python analyze_file.py signals/sine_1000.wav                      # калибровка синусом
    python analyze_file.py rec.wav --algorithm goertzel --step 128 --index 3

Зависимости: numpy + matplotlib + stdlib (wave).
soundfile используется, если он уже установлен (умеет float32 WAV),
иначе файл читается штатным модулем wave (PCM 8/16/24/32 bit).
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import wave
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from numpy.typing import NDArray

from config import Config
from dsp_utils import amplitude_spectrum, pick_frame, rms
from dtmf_decoder import DTMFDetector

logger: logging.Logger = logging.getLogger("dtmf.analyze_file")


# ---------------------------------------------------------------------------
# Загрузка WAV
# ---------------------------------------------------------------------------
def _load_wav_wave(filepath: str) -> Tuple[NDArray[np.float64], int]:
    """Чтение PCM WAV штатным модулем wave (без внешних зависимостей)."""
    with wave.open(filepath, "rb") as wf:
        nch = wf.getnchannels()
        width = wf.getsampwidth()
        fs = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if width == 1:
        x = (np.frombuffer(raw, dtype=np.uint8).astype(np.float64) - 128.0) / 128.0
    elif width == 2:
        x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        v = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8)
             | (b[:, 2].astype(np.int32) << 16))
        x = ((v ^ 0x800000) - 0x800000).astype(np.float64) / 8388608.0
    elif width == 4:
        x = np.frombuffer(raw, dtype=np.int32).astype(np.float64) / 2147483648.0
    else:
        raise ValueError(f"Неподдерживаемая разрядность WAV: {width * 8} bit")
    if nch > 1:
        logger.warning("Многоканальный WAV (%d кан.) -> моно (среднее)", nch)
        x = x.reshape(-1, nch).mean(axis=1)
    return x, fs


def load_wav(filepath: str) -> Tuple[NDArray[np.float64], int]:
    """Загрузить WAV в моно float64. soundfile — если есть, иначе wave."""
    if not filepath or not os.path.exists(filepath):
        raise FileNotFoundError(f"WAV file not found: {filepath}")
    try:
        import soundfile as sf
    except ImportError:
        sf = None
    if sf is not None:
        data, fs = sf.read(filepath, dtype="float32", always_2d=False)
        data = np.asarray(data, dtype=np.float64)
        if data.ndim > 1:
            logger.warning("Многоканальный WAV (%d кан.) -> моно (среднее)", data.shape[1])
            data = data.mean(axis=1)
    else:
        try:
            data, fs = _load_wav_wave(filepath)
        except (wave.Error, EOFError) as exc:
            raise ValueError(
                f"Не удалось прочитать WAV штатным модулем ({exc}). "
                f"Для float32 WAV нужен soundfile либо пересохраните как PCM 16-bit."
            ) from exc
    if data.size == 0:
        raise ValueError(f"Пустой аудиофайл: {filepath}")
    logger.info("Загружен %s: %.3f с, %d отсчётов, %d Гц",
                os.path.basename(filepath), len(data) / fs, len(data), fs)
    return data, fs


# ---------------------------------------------------------------------------
# Сканирование файла
# ---------------------------------------------------------------------------
def scan(data: NDArray[np.float64], fs: int, detector: DTMFDetector,
         chunk: int, step: int, min_gap_ms: float) -> List[Dict[str, Any]]:
    """Прогнать файл окнами с перекрытием, вернуть список срабатываний."""
    detections: List[Dict[str, Any]] = []
    min_gap = int(min_gap_ms * fs / 1000.0)
    total = max(0, (len(data) - chunk) // step + 1)
    logger.info("Сканирование: %d окон (N=%d, шаг=%d, перекрытие=%d)",
                total, chunk, step, chunk - step)
    i = 0
    while i + chunk <= len(data):
        symbol = detector.detect(data[i:i + chunk])
        if symbol:
            if (detections and detections[-1]["symbol"] == symbol
                    and i - detections[-1]["start"] < min_gap):
                logger.debug("Повтор '%s' на %.3f с подавлен (min-gap)", symbol, i / fs)
            else:
                detections.append({"n": len(detections) + 1, "start": i,
                                   "time": i / fs, "symbol": symbol})
                logger.info("[%07.3f с] '%s'", i / fs, symbol)
        i += step
    return detections


def _noise_floor(data: NDArray[np.float64], chunk: int) -> float:
    """Оценка шумового пола по нижней квинтили RMS окон файла."""
    if len(data) < chunk:
        return 0.0
    hop = max(1, chunk // 2)
    values = [rms(data[s:s + chunk]) for s in range(0, len(data) - chunk + 1, hop)]
    return float(np.percentile(values, 20)) if values else 0.0


# ---------------------------------------------------------------------------
# Подготовка отчётов
# ---------------------------------------------------------------------------
def _context_around(data: NDArray[np.float64], fs: int, frame_start: int,
                    chunk: int, context_ms: float) -> Tuple[NDArray[np.float64], int]:
    """Вырезать контекст вокруг кадра, вернуть (контекст, смещение кадра)."""
    n_ctx = int(context_ms * fs / 1000.0)
    if len(data) <= n_ctx:
        return data, frame_start
    center = frame_start + chunk // 2
    c0 = max(0, min(center - n_ctx // 2, len(data) - n_ctx))
    return data[c0:c0 + n_ctx], frame_start - c0


def build_report(data: NDArray[np.float64], fs: int, cfg: Config,
                 detector: DTMFDetector, det: Dict[str, Any],
                 context_ms: float, source: str) -> Dict[str, Any]:
    """Выбрать кадр ВНУТРИ тона и собрать данные для AnalysisView."""
    N = cfg.chunk_size
    lo = max(0, det["start"] - N)
    hi = min(len(data), det["start"] + 2 * N)
    off, score = pick_frame(data[lo:hi], N, fs, cfg.all_dtmf_freqs, cfg.frame_hop)
    frame_start = lo + off
    frame = data[frame_start:frame_start + N]
    meta = detector.measure(frame)
    if meta.get("symbol") != det["symbol"]:      # страховка: кадр должен быть того же тона
        frame_start = det["start"]
        frame = data[frame_start:frame_start + N]
        meta = detector.measure(frame)
        score = 0.0
    context, offset = _context_around(data, fs, frame_start, N, context_ms)
    meta = dict(meta)
    meta.update({"source_file": os.path.basename(source), "source_time": det["time"],
                 "detection_n": det["n"], "frame_start": frame_start,
                 "frame_score": score, "trigger": "file"})
    return {"n": det["n"], "symbol": det["symbol"], "time": det["time"],
            "context": context, "frame": frame, "offset": offset, "meta": meta}


def build_fallback(data: NDArray[np.float64], fs: int, cfg: Config,
                   detector: DTMFDetector, context_ms: float,
                   source: str) -> Dict[str, Any]:
    """DTMF не найден (например, чистый синус) — показать самый громкий кадр."""
    N = cfg.chunk_size
    if len(data) < N:
        data = np.pad(data, (0, N - len(data)))
    hop = max(1, N // 4)
    start = max(range(0, len(data) - N + 1, hop), key=lambda s: rms(data[s:s + N]))
    frame = data[start:start + N]
    meta = dict(detector.measure(frame))
    meta["symbol"] = None
    meta["candidate"] = "no_dtmf"
    meta["low_freq"] = 0          # маркеры DTMF не ставим — сигнал не DTMF
    meta["high_freq"] = 0
    meta["low_meas"] = {}
    meta["high_meas"] = {}
    meta["source_file"] = os.path.basename(source)
    meta["frame_start"] = start
    meta["trigger"] = "file (fallback: max RMS)"
    freqs, mag_db, _ = amplitude_spectrum(frame, fs)
    k = int(np.argmax(mag_db[1:])) + 1
    meta["dominant_peak_hz"] = float(freqs[k])
    logger.warning("DTMF не найден. Кадр с максимумом RMS на %.3f с, "
                   "доминирующий пик %.1f Гц (%.1f дБ)",
                   start / fs, freqs[k], mag_db[k])
    context, offset = _context_around(data, fs, start, N, context_ms)
    return {"n": 0, "symbol": "?", "time": start / fs, "context": context,
            "frame": frame, "offset": offset, "meta": meta}


def print_table(reports: List[Dict[str, Any]]) -> None:
    """Сводная таблица для пояснительной записки."""
    print("\n" + "=" * 78)
    print("РЕЗУЛЬТАТЫ АНАЛИЗА ФАЙЛА")
    print("=" * 78)
    print(f"{'N':>3} {'время, с':>9} {'символ':>7} {'f_low, Гц':>11} {'f_high, Гц':>11}"
          f" {'twist, дБ':>10} {'margin, дБ':>11}")
    print("-" * 78)
    for r in reports:
        m = r["meta"]
        lm, hm = m.get("low_meas") or {}, m.get("high_meas") or {}
        fl = f"{lm['f_hat']:.1f}" if lm else "-"
        fh = f"{hm['f_hat']:.1f}" if hm else "-"
        print(f"{r['n']:>3} {r['time']:>9.3f} {str(m.get('symbol') or '?'):>7}"
              f" {fl:>11} {fh:>11} {m.get('twist_db', 0.0):>10.1f}"
              f" {m.get('margin_db', 0.0):>11.1f}")
    print("=" * 78)
    seq = "".join(str(r["meta"].get("symbol") or "") for r in reports)
    print("Последовательность: " + (seq if seq else "(нет DTMF)"))
    print("=" * 78)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Анализ DTMF из WAV-файла с отчётом AnalysisView",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("filepath", type=str, help="Путь к WAV-файлу")
    p.add_argument("--algorithm", choices=["goertzel", "fft"], default="fft")
    p.add_argument("--chunk-size", type=int, choices=[512, 1024, 2048, 4096], default=1024)
    p.add_argument("--step", type=int, default=256, help="Шаг между окнами, отсчётов")
    p.add_argument("--cooldown", type=int, default=4, help="Кадров cooldown после символа")
    p.add_argument("--threshold", type=float, default=None, help="Порог RMS")
    p.add_argument("--min-gap-ms", type=float, default=150.0,
                   help="Минимальный интервал между одинаковыми символами, мс")
    p.add_argument("--context-ms", type=float, default=1000.0,
                   help="Длина контекста, вырезаемого вокруг кадра, мс")
    p.add_argument("--overview-ms", type=float, default=300.0,
                   help="Окно обзора вокруг кадра на 1-м графике, мс")
    p.add_argument("--zoom-ms", type=float, default=10.0,
                   help="Сколько мс показывать крупным планом на 2-м графике")
    p.add_argument("--index", type=int, default=1,
                   help="С какого по счёту символа начать показ (1-based)")
    p.add_argument("--save-all", action="store_true",
                   help="Сохранить отчёты по ВСЕМ символам (без ожидания клавиш)")
    p.add_argument("--no-gui", action="store_true", help="Без окон (только таблица/сохранение)")
    p.add_argument("--report-dir", type=str, default="reports")
    p.add_argument("--pi", action="store_true", help="Профиль Raspberry Pi: окна поменьше")
    p.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    p.add_argument("--pause", type=float, default=0.0, help="Устарело, игнорируется")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.getLogger().setLevel(getattr(logging, args.log_level))

    try:
        data, fs = load_wav(args.filepath)
    except (FileNotFoundError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    try:
        cfg = Config(sample_rate=fs, chunk_size=args.chunk_size,
                     algorithm=args.algorithm, cooldown_frames=args.cooldown)
    except ValueError as exc:
        logger.error("Конфигурация не подходит для этого файла: %s", exc)
        logger.error("Пересохраните WAV с частотой 8000/16000/44100/48000 Гц (PCM 16-bit).")
        return 1
    if len(data) < cfg.chunk_size:
        logger.error("Файл короче одного кадра: %d < %d отсчётов", len(data), cfg.chunk_size)
        return 1
    if args.threshold is not None:
        object.__setattr__(cfg, "energy_threshold", args.threshold)
    object.__setattr__(cfg, "overview_ms", args.overview_ms)
    object.__setattr__(cfg, "zoom_ms", args.zoom_ms)
    if args.pi:
        object.__setattr__(cfg, "window_figsize", (8.0, 4.5))
        object.__setattr__(cfg, "report_dpi", 80)

    detector = DTMFDetector(cfg)
    if not hasattr(detector, "measure") or not hasattr(detector, "set_noise_floor"):
        logger.error("Нужен обновлённый dtmf_decoder.py (методы measure / set_noise_floor).")
        return 1
    floor = _noise_floor(data, cfg.chunk_size)
    detector.set_noise_floor(floor)
    logger.info("Шумовой пол файла: %.4f -> порог RMS: %.4f", floor, detector.threshold)

    detections = scan(data, fs, detector, cfg.chunk_size, max(1, args.step), args.min_gap_ms)
    reports = [build_report(data, fs, cfg, detector, d, args.context_ms, args.filepath)
               for d in detections]
    if not reports:
        reports = [build_fallback(data, fs, cfg, detector, args.context_ms, args.filepath)]
    print_table(reports)

    if args.no_gui and not args.save_all:
        return 0

    # Backend выбираем ДО импорта pyplot (который тянет analysis_view)
    if args.no_gui or args.save_all:
        import matplotlib
        matplotlib.use("Agg")
    from analysis_view import AnalysisView

    device = f"file: {os.path.basename(args.filepath)}"

    def _make(rep: Dict[str, Any]) -> Any:
        return AnalysisView(cfg, rep["context"], rep["frame"], rep["meta"],
                            device_name=device, frame_offset=rep["offset"])

    if args.save_all:
        for rep in reports:
            view = _make(rep)
            view.show()
            view.save_report(args.report_dir)
            paths = view.saved_paths
            view.close()
            print(f"[{rep['n']}] '{rep['symbol']}' -> {len(paths)} PNG в '{args.report_dir}'",
                  file=sys.stderr)
        return 0

    k = max(0, min(args.index - 1, len(reports) - 1))
    while 0 <= k < len(reports):
        rep = reports[k]
        print(f"\nОтчёт {k + 1}/{len(reports)}: символ '{rep['symbol']}' "
              f"({rep['time']:.3f} с). R — следующий, S — сохранить и дальше, Q — выход.",
              file=sys.stderr)
        view = _make(rep)
        view.show()
        key = view.wait_for_key(save_dir=args.report_dir)
        for path in view.saved_paths:
            print(f"Report saved to: {path}", file=sys.stderr)
        view.close()
        if key in ("r", "R", "s", "S"):
            k += 1
            continue
        break
    return 0


if __name__ == "__main__":
    sys.exit(main())