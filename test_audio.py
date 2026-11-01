"""
Тестовый скрипт для диагностики аудиоустройств.

Запуск: python test_audio.py [--device INDEX]

Проверяет:
1. Можно ли открыть устройство
2. Получаются ли данные в callback
3. Какой RMS у сигнала
"""

import sys
import time

import numpy as np
import sounddevice as sd


def test_device(device_index: int, sample_rate: int = 8000, blocksize: int = 1024):
    """Протестировать конкретное аудиоустройство."""
    all_devices = sd.query_devices()

    if device_index >= len(all_devices):
        print(f"ERROR: Device index {device_index} out of range (max {len(all_devices) - 1})")
        return False

    dev = all_devices[device_index]
    print(f"\n{'=' * 60}")
    print(f"Testing device [{device_index}]: {dev['name']}")
    print(f"  Input channels: {dev['max_input_channels']}")
    print(f"  Output channels: {dev['max_output_channels']}")
    print(f"  Default input: {device_index == sd.default.device[0]}")
    print(f"{'=' * 60}\n")

    # Проверяем, есть ли входные каналы
    if dev["max_input_channels"] == 0:
        print("SKIP: Device has no input channels")
        return False

    # Пробуем открыть поток
    data_received = []
    callback_error = None
    frame_count = [0]

    def callback(indata, frames, time_info, status):
        frame_count[0] += 1
        if status:
            print(f"  Callback status: {status}")
        if indata is None:
            print("  ERROR: indata is None!")
            return
        if len(indata) == 0:
            print("  ERROR: indata is empty!")
            return
        rms = np.sqrt(np.mean(np.square(indata[:, 0] if indata.ndim > 1 else indata)))
        data_received.append(rms)

    stream = None
    try:
        print(f"Opening stream: samplerate={sample_rate}, blocksize={blocksize}, channels=1")
        stream = sd.InputStream(
            device=device_index,
            samplerate=sample_rate,
            blocksize=blocksize,
            channels=1,
            callback=callback,
        )
        stream.start()
        print("Stream started successfully!\n")

        # Ждём данные
        print("Recording for 3 seconds...")
        start = time.time()
        while time.time() - start < 3:
            time.sleep(0.1)
            # Проверяем, есть ли данные
            if data_received:
                last_rms = data_received[-1]
                if last_rms > 0.001:
                    print(f"  Frame #{frame_count[0]}: RMS={last_rms:.4f} (SIGNAL DETECTED)")
                else:
                    print(f"  Frame #{frame_count[0]}: RMS={last_rms:.6f} (silence)")

        stream.stop()
        stream.close()

        # Анализируем результаты
        print(f"\n{'=' * 60}")
        print(f"Results:")
        print(f"  Total frames: {frame_count[0]}")
        print(f"  Data points: {len(data_received)}")

        if data_received:
            avg_rms = np.mean(data_received)
            max_rms = max(data_received)
            print(f"  Average RMS: {avg_rms:.4f}")
            print(f"  Max RMS: {max_rms:.4f}")

            if max_rms > 0.01:
                print(f"  Status: WORKING (signal detected)")
                return True
            elif max_rms > 0.001:
                print(f"  Status: WEAK SIGNAL (speak louder)")
                return True
            else:
                print(f"  Status: NO SIGNAL (check microphone connection)")
                return False
        else:
            print(f"  Status: NO DATA (callback may have failed)")
            return False

    except Exception as e:
        print(f"\nERROR opening stream: {e}")
        import traceback
        traceback.print_exc()
        if stream:
            try:
                stream.stop()
                stream.close()
            except:
                pass
        return False


def main():
    # Парсим аргументы
    device_index = -1
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == "--device" and i + 1 < len(args):
            device_index = int(args[i + 1])
        elif arg == "--list":
            # Показать все устройства
            all_devices = sd.query_devices()
            print("\nAvailable devices:")
            for idx, dev in enumerate(all_devices):
                if dev["max_input_channels"] > 0:
                    default = " [DEFAULT]" if idx == sd.default.device[0] else ""
                    print(f"  [{idx}] {dev['name']} (in={dev['max_input_channels']}){default}")
            print()
            return

    if device_index == -1:
        print("Usage: python test_audio.py [--device INDEX]")
        print("  Use --list to see available devices")
        print("  If no --device specified, tests default input device")
        return

    success = test_device(device_index)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
