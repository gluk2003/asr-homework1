# ДЗ 1: BPE-153 и эксперт по коротким фразам

**Подтверждённый вариант сервера № 2:** 153 токена BPE, специализация «короткие фразы».
Общая модель заново дообучена с новым словарём, затем на её основе обучен эксперт.

- [Отчёт PDF](report/homework1_report.pdf)
- [Выполненный Notebook с графиками и аудио](homework1.ipynb)
- [Обе обученные модели — релиз v2.0.0](https://github.com/gluk2003/asr-homework1/releases/tag/v2.0.0)
- [Параметры варианта](assignment.json)

Релиз v1.0.0 с BPE-256 и шумовым экспертом сохранён как архив прежнего опыта.
Он не соответствует уточнённому варианту; для сдачи используйте **v2.0.0**.

## Что считается короткой фразой

Целая реальная запись длительностью **≤3 с** и текстом **от 1 до 5 слов**.
Аудио не обрезается и не зашумляется.
Отбор идёт отдельно внутри исходных train/val/test; текст, аудио и split сохраняются.

Общая модель: 3993 train и 299 validation после проверки CTC.
Эксперт: **630 train / 44 validation / 67 test**.
В каждой выборке эксперта представлены СОВА и SberGolos. Подробности: [selection.json](data/expert/selection.json).

## Реальные результаты

| Модель | Тест | Записей | WER, % ↓ | CER, % ↓ | Точное предложение, % ↑ |
|---|---|---:|---:|---:|---:|
| Общая | Весь test | 300 | 29.15 | 7.91 | 27.00 |
| Эксперт | Весь test | 300 | 29.81 | 8.23 | 27.00 |
| Общая | Короткие фразы | 67 | 30.53 | 8.59 | 41.79 |
| Эксперт | Короткие фразы | 67 | 30.97 | 8.36 | 40.30 |

Изменение WER эксперта на коротких фразах: **+0.44 п.п.**; отрицательное значение означает улучшение.
В этом опыте эксперт не улучшил WER: 70 словесных ошибок против 69 у общей модели на 226 словах.
Обе модели сравниваются на одних и тех же записях внутри каждого теста.
Короткий test — подмножество общего test. Все гипотезы и метрики — в `evaluation/`.

![Общая модель](report/general_learning.png)

![Эксперт по коротким фразам](report/expert_learning.png)

## Архитектура и обучение

NeMo EncDecCTCModelBPE, энкодер FastConformer: 17 блоков, размерность 512, 8 голов,
subsampling ×8. Энкодер и совместимые строки CTC-головы перенесены из учебной
FastConformer-Hybrid-TDT-CTC-BPE модели. Обучаются последние два блока энкодера и CTC-голова.

Собственный SentencePiece: **153 токена включая `<unk>`; 154 CTC-класса с blank**.
Он обучен только на train; проверены отсутствие unknown и восстановление текстов.
Максимальная длина подслова 12 сравнена с 4 на validation, test при выборе не используется.

Общая модель: 6 эпох, lr=0.0002; эксперт: 3 эпох,
lr=5e-05. AdamW, cosine decay, warmup 10%, batch 8,
accumulation 2, FP32, Tesla V100 32 GB.
Лучший checkpoint выбран по нативному validation WER NeMo. Дополнительный `transcribe`
использован для CER и точного совпадения фраз; на графиках показаны оба validation WER.
Все test-метрики рассчитаны единообразно через `transcribe`.

## Скачать модели

```bash
gh release download v2.0.0 --repo gluk2003/asr-homework1 --pattern general.nemo --dir runs/general
gh release download v2.0.0 --repo gluk2003/asr-homework1 --pattern expert.nemo --dir runs/expert
```

Размеры и SHA-256 обеих моделей: [model_checksums.json](model_checksums.json).
Внутри `.nemo` сохранены веса, конфигурация и собственный токенизатор.

## Воспроизведение

CPU-проверки, Python 3.11:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q
```

Тесты проверяют обработку данных, токенизацию, метрики, границы отбора коротких фраз,
сохранение исходного аудио и защиту от пересечений train/val/test.
Синтетические сигналы в технических тестах не измеряют качество ASR.

Для обучения нужны GPU-среда NeMo 3.0.0 / Lightning 2.4.0 и исходные учебные материалы:

```text
/share/sova/sova3_man.json
/share/dataset/train/10hours.jsonl
/share/dataset/test/{crowd,farfield}/manifest.jsonl
/share/asr/FastConformer-Hybrid-TDT-CTC-BPE.nemo
```

Создайте **новую пустую папку**, скопируйте только корневые `*.py`, `config.json`,
`assignment.json` и `requirements*.txt`. В подготовленной GPU-среде выполните:

```bash
python server_dataset.py
python run_server_experiment.py
python export_artifacts.py
pip install -r requirements-report.txt
python build_results.py
```

В фактическом опыте вместо повторной обработки тех же исходников выполнен
`python reuse_prepared.py /tf/homework1_golikov`: переиспользовано прошедшее QC аудио
и исходное разбиение, восстановлены train/val **до старого CTC-фильтра**.
Токенизатор, CTC-фильтр и обе модели созданы заново. Исходная папка не изменялась.
`reuse_prepared.py` — альтернативный первый шаг, запускать его вместе с `server_dataset.py` не нужно.

Манифесты содержат абсолютные пути серверного эксперимента. Полные корпуса и исходная
предобученная модель в Git не включены. `samples/` содержит выбранные аудиопримеры.
Снимки фактической среды: `environment-cpu.txt` и `runs/*/environment.txt`.

## Данные

Происхождение данных: [data_provenance.json](data_provenance.json).
Условия использования сторонних корпусов и исходной модели определяются их правообладателями.
