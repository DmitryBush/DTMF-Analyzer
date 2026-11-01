"""
Быстрый тест: захват аудио без GUI для проверки диагностики.
"""

import time

from audio_capture import AudioCapture
from config import Config


def main():
    print("=" * 60)
    print("Audio Capture Test (no GUI)")
    print("=" * 60)

    config = Config(input_device=0)
    ac = AudioCapture(config)

    print(f"\nStarting capture on device {config.input_device}...")
    print("Speak into the microphone now!\n")

    ac.start()

    # Захватываем 15 секунд
    start = time.time()
    frame_count = 0
    last_stats = time.time()

    try:
        while time.time() - start < 15:
            chunk = ac.get_chunk()
            if chunk is not None:
                frame_count += 1

            now = time.time()
            if now - last_stats >= 2.0:
                stats = ac.get_stats()
                elapsed = now - start
                print(
                    f"Time: {elapsed:6.1f}s | Frames: {stats['frames']:5d} | "
                    f"FPS: {stats['fps']:6.1f} | Xruns: {stats['xruns']:3d} | "
                    f"Buffer: {stats['buffer_size']}"
                )
                last_stats = now

            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\nInterrupted by user")

    # Проверка перед остановкой
    print(f"\nBefore stop: running={ac._running}, frames={ac._frame_count}")

    ac.stop()

    # Финальная статистика
    stats = ac.get_stats()
    print("\n" + "=" * 60)
    print("FINAL STATISTICS:")
    print(f"  Duration: {stats['elapsed_seconds']:.1f} seconds")
    print(f"  Frames processed: {stats['frames']}")
    print(f"  Average FPS: {stats['fps']:.1f}")
    print(f"  Xruns (overruns): {stats['xruns']}")
    print(f"  Buffer size: {stats['buffer_size']}")
    print(f"  History size: {stats['history_size']}")
    print("=" * 60)

    if stats['xruns'] > 0:
        print("\nWARNING: Xruns detected! Try --chunk-size 512")
    else:
        print("\nOK: No xruns detected")


if __name__ == "__main__":
    main()
