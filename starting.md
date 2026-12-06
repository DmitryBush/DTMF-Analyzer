# сначала синусоида (эталоны из генератора)
python analyze_file.py signals/sine_1000.wav
python analyze_file.py signals/sine_697.wav --zoom-ms 5

# вся последовательность: листаем символы клавишей R
python analyze_file.py signals/dtmf_all.wav

# сразу все отчёты в PNG для записки (16 символов × 4 графика), без окон
python analyze_file.py signals/dtmf_all.wav --save-all --no-gui --report-dir reports

# то же через main.py
python main.py --file signals/dtmf_all.wav --report --save-report --no-gui

# запись с акустического канала RPi
python analyze_file.py rec_rpi.wav --step 128 --pi

---

Как крутить под препода
```bash
python main.py --once --save-report            # меню устройств → захват → 4 окна
python main.py --once --overview-ms 200        # ещё плотнее обрезать 1-й график
python main.py --once --zoom-ms 5              # 40 отсчётов — совсем «поштучно»
python main.py --once --pi                     # маленькие окна для экрана RPi
```
Для эталонной синусоиды (signals/sine_1000.wav, 8 отсчётов на период) 2-е окно при --zoom-ms 10 покажет ровно 10 периодов с видимыми точками — то, что он просил «сначала посмотреть на синусоиду».

---

```bash
python main.py --gen-all                       # 18 WAV: 2 синуса + 16 тонов + вся строка
python main.py --file signals/sine_1000.wav --step 256   # сначала синусоида (эталон)
python main.py --file signals/dtmf_all.wav --step 256    # потом DTMF
python main.py --once --save-report --pi       # микрофон, отчёт по одному кадру
python main.py --gen "1A2" --play              # кодер -> динамик (акустический канал)
```

Два момента, за которыми присмотреть
visualizer.py я не трогал, но энергии теперь в шкале A² (≈0.06 для тона 0.25) вместо прежних ~10⁴–10⁵. Если в живом графике зашиты фиксированные ylim или пороги — поправьте там числа (или переведите ось в dB: 10*log10(e)).
Дефолты сменились: sample_rate=8000, chunk_size=1024, algorithm=fft. Если у вас в скриптах был расчёт на 44100/512 — передавайте параметры явно через CLI.

---

**Режим 1: Захват с микрофона в реальном времени:**
* Посмотреть список доступных микрофонов:


```bash
python main.py --list-devices

```


* Запустить распознавание с микрофона (для максимальной отзывчивости на короткие нажатия рекомендуется `--chunk-size 512`):


```bash
python main.py --chunk-size 512

```


* Если микрофон тихий или динамик телефона далеко, можно снизить порог шума:


```bash
python main.py --chunk-size 512 --threshold 0.01

```


* На Raspberry Pi (облегчённая графика):


```bash
python main.py --chunk-size 512 --pi

```




3. **Режим 2: Проверка на записанном WAV-файле:**
* Быстрый прогон файла на максимальной скорости с выводом итогового графика и всей последовательности нажатий:


```bash
python main.py --file ваш_файл.wav --realtime-factor 0 --step 256

```


* Прогон WAV-файла в реальном времени с живой анимацией спектра:


```bash
python main.py --file ваш_файл.wav --step 256

```


* Либо через отдельный скрипт `analyze_file.py` (без задержек между символами):


```bash
python analyze_file.py ваш_файл.wav --step 256 --pause 0

```