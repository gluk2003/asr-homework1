> **Вариант уточнён:** сервер 2 — BPE-153 и эксперт по коротким фразам.
> Модели и результаты релиза v1.0.0 (BPE-256, шумовой эксперт) относятся к прежнему эксперименту и не соответствуют варианту. Исправленная версия готовится.

# Домашнее задание 1: распознавание речи

Общая ASR-модель и эксперт для речи с шумом на базе NeMo FastConformer CTC.
Модели обучены на сервере № 2 с Tesla V100 32 GB; приведены фактические результаты.

- [Отчёт PDF](report/homework1_report.pdf)
- [Выполненный Jupyter Notebook с графиками и аудио](homework1.ipynb)
- [Обученные модели — релиз v1.0.0](https://github.com/gluk2003/asr-homework1/releases/tag/v1.0.0)
- [Происхождение данных и ограничения](data_provenance.json)

## Результаты

Каждый тест содержит 300 записей и 2130 эталонных слов. Для обеих моделей
использованы одинаковые записи и один способ расчёта метрик через `transcribe`.

| Модель | Тест | WER, % ↓ | CER, % ↓ | Точное совпадение фразы, % ↑ |
|---|---|---:|---:|---:|
| Общая | Чистый | 23.43 | 6.64 | 31.00 |
| Эксперт | Чистый | 22.82 | 6.31 | 30.33 |
| Общая | Шум 5–20 дБ | 35.82 | 13.21 | 22.67 |
| Эксперт | Шум 5–20 дБ | 35.26 | 13.01 | 23.00 |

На шумном тесте улучшение WER составляет 0.56 процентного пункта;
статистическая значимость не оценивалась. Полные гипотезы и метрики — в `evaluation/`.

![Обучение общей модели](report/general_learning.png)

![Дообучение шумового эксперта](report/expert_learning.png)

## Эксперимент

- Источники: SOVA и SberGolos. После проверок качества — 3998 обучающих записей;
  после проверки длины CTC — 3996. Validation: 299; test: 300.
- Аудио: mono PCM16, 16 кГц, ограничение 20 секунд; фактическая выборка 0.5–16 секунд.
- Собственный SentencePiece BPE: 256 токенов, включая `<unk>`; CTC blank отдельно.
  Максимальная длина подслова — 12; сравнение с длиной 4 сохранено в `tokenizer/`.
- FastConformer: 17 блоков, размерность 512, 8 голов, subsampling ×8.
  Энкодер перенесён из учебного checkpoint; обучаются последние два блока и CTC-голова.
- Общая модель: 6 эпох, learning rate `2e-4`; эксперт: 3 эпохи, `5e-5`.
  AdamW, cosine decay, warmup 10%, batch 8, accumulation 2, FP32.
- Эксперт: аддитивный гауссов шум с SNR 5–20 дБ. Токенизатор общий.
- Лучшие checkpoint выбраны по нативному NeMo validation WER. Отдельная оценка
  через `transcribe` даёт немного другие validation WER; оба ряда показаны в отчёте.

Параметры BPE-256 и шумового эксперта выбраны самостоятельно. Таблица вариантов
преподавателя не найдена; соответствие варианту и командная часть не подтверждены.
Идентификаторы дикторов и исходных книг недоступны: независимость по дикторам
не гарантирована. Состав предобучения неизвестен; test отложен только от нашего
дообучения. Синтетический шум не охватывает все реальные шумовые условия.

## Скачать модели

Файлы `general.nemo` и `expert.nemo` приложены к релизу; каждый занимает
436 019 200 байт. Модели содержат токенизатор и восстанавливаются средствами NeMo.
Для приватного репозитория команды требуют авторизации GitHub CLI.

```bash
gh release download v1.0.0 --repo gluk2003/asr-homework1 --pattern general.nemo --dir runs/general
gh release download v1.0.0 --repo gluk2003/asr-homework1 --pattern expert.nemo --dir runs/expert
python - <<'PY'
import hashlib, json
from pathlib import Path
for name, expected in json.loads(Path('model_checksums.json').read_text()).items():
    path = Path(name)
    with path.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    assert path.stat().st_size == expected['bytes'], name
    assert digest == expected['sha256'], name
    print(name, 'OK')
PY
```

## Воспроизведение

CPU-проверки (Python 3.11):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -q
```

17 технических тестов проверяют подготовку данных, токенизатор и метрики.
Синтетические сигналы в тестах не используются для оценки качества ASR.

Обучение требует GPU-среды NeMo 3.0.0 / Lightning 2.4.0 и исходных учебных файлов:

```text
/share/sova/sova3_man.json
/share/dataset/train/10hours.jsonl
/share/dataset/test/{crowd,farfield}/manifest.jsonl
/share/asr/FastConformer-Hybrid-TDT-CTC-BPE.nemo
```

Фактическая среда записана в `runs/general/environment.txt` и
`runs/expert/environment.txt`. Эти файлы — снимки среды, включая платформенные
зависимости; они не являются переносимыми lock-файлами.
Полные корпуса и исходная предобученная модель в репозиторий не включены.
Манифесты в `data/` содержат пути исходного эксперимента на сервере.

Для повторного обучения создайте **новую пустую папку**, скопируйте туда только
`*.py`, `config.json` и `requirements*.txt` из корня репозитория, обеспечьте доступ
к указанным корпусам и запустите в подготовленной GPU-среде:

```bash
python server_dataset.py
python run_server_experiment.py
python export_artifacts.py
python build_results.py
```

Сборка отчёта дополнительно требует `nbformat`, `matplotlib`, `reportlab`, `IPython`
и шрифт DejaVu Sans (путь проверяется в `build_results.py`). CUDA CTC backward
не гарантирует битовую воспроизводимость. Исходный общий checkpoint нужен для
повторного обучения, но не для инференса сохранённых моделей.

## Состав репозитория

| Путь | Содержимое |
|---|---|
| `asr_hw.py`, `server_dataset.py` | Подготовка, разбиение, проверки аудио, токенизация и шум |
| `train.py`, `run_server_experiment.py` | Обучение и последовательность экспериментов |
| `evaluate.py`, `plot_metrics.py`, `build_results.py` | Метрики, графики и отчёт |
| `tokenizer/`, `tokenizer_ablation/` | Токенизаторы и сравнение параметров |
| `data/`, `server_input.jsonl` | Манифесты, статистика и исключённые записи |
| `runs/` | Конфигурации, журналы метрик и TensorBoard |
| `evaluation/`, `samples/` | Гипотезы, метрики и выбранные аудиопримеры |
| `verification.txt`, `model_checksums.json` | Выполненные проверки и SHA-256 моделей |

Данные и исходная модель происходят из учебной серверной среды. Их условия
использования определяются соответствующими правообладателями; отдельная
лицензия на сторонние материалы здесь не предоставляется.
