"""Создаёт README по измеренным результатам исправленного варианта."""
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
j=lambda p: json.loads((ROOT/p).read_text())

def main():
    cfg=j('config.json');sel=j('data/expert/selection.json');ctc=j('data/general/ctc_filter.json')
    results={name:j(f'evaluation/{name}/metrics.json')['overall'] for name in ['general_all','expert_all','general_short','expert_short']}
    table='| Модель | Тест | Записей | WER, % ↓ | CER, % ↓ | Точное предложение, % ↑ |\n|---|---|---:|---:|---:|---:|\n'
    for name,r in results.items():
        model,domain=name.split('_')
        table+=f"| {'Общая' if model=='general' else 'Эксперт'} | {'Весь test' if domain=='all' else 'Короткие фразы'} | {r['records']} | {100*r['wer']:.2f} | {100*r['cer']:.2f} | {100*r['sentence_accuracy']:.2f} |\n"
    change=100*(results['expert_short']['wer']-results['general_short']['wer'])
    errors=lambda r:sum(r[k] for k in ['substitutions','deletions','insertions'])
    outcome='не улучшил' if change>=0 else 'улучшил'
    body=f"""# ДЗ 1: BPE-153 и эксперт по коротким фразам

**Подтверждённый вариант сервера № 2:** 153 токена BPE, специализация «короткие фразы».
Общая модель заново дообучена с новым словарём, затем на её основе обучен эксперт.

- [Отчёт PDF](report/homework1_report.pdf)
- [Выполненный Notebook с графиками и аудио](homework1.ipynb)
- [Обе обученные модели — релиз v2.0.0](https://github.com/gluk2003/asr-homework1/releases/tag/v2.0.0)
- [Вариант и поиск определения](assignment.json)

Релиз v1.0.0 с BPE-256 и шумовым экспертом сохранён как архив прежнего опыта.
Он не соответствует уточнённому варианту; для сдачи используйте **v2.0.0**.

## Что считается короткой фразой

Целая реальная запись длительностью **≤{sel['max_duration']:g} с** и текстом **от 1 до {sel['max_words']} слов**.
Точный числовой порог не найден в PDF и просмотренных доступных ASR-материалах сервера;
он выбран до обучения с разрешения пользователя. Аудио не обрезается и не зашумляется.
Отбор идёт отдельно внутри исходных train/val/test; текст, аудио и split сохраняются.

Общая модель: {ctc['train']['after']} train и {ctc['val']['after']} validation после проверки CTC.
Эксперт: **{sel['train']['records']} train / {sel['val']['records']} validation / {sel['test']['records']} test**.
В каждой выборке эксперта представлены СОВА и SberGolos. Подробности: [selection.json](data/expert/selection.json).

## Реальные результаты

{table}
Изменение WER эксперта на коротких фразах: **{change:+.2f} п.п.**; отрицательное значение означает улучшение.
В этом опыте эксперт {outcome} WER: {errors(results['expert_short'])} словесных ошибок против {errors(results['general_short'])} у общей модели на {results['general_short']['reference_words']} словах.
Обе модели сравниваются на одних и тех же записях внутри каждого теста.
Короткий test — подмножество общего test, эти оценки не независимы.
Статистическая значимость различий не оценивалась. Все гипотезы и метрики — в `evaluation/`.

![Общая модель](report/general_learning.png)

![Эксперт по коротким фразам](report/expert_learning.png)

## Архитектура и обучение

NeMo EncDecCTCModelBPE, энкодер FastConformer: 17 блоков, размерность 512, 8 голов,
subsampling ×8. Энкодер и совместимые строки CTC-головы перенесены из учебной
FastConformer-Hybrid-TDT-CTC-BPE модели. Обучаются последние два блока энкодера и CTC-голова.

Собственный SentencePiece: **153 токена включая `<unk>`; 154 CTC-класса с blank**.
Он обучен только на train; проверены отсутствие unknown и восстановление текстов.
Максимальная длина подслова 12 сравнена с 4 на validation, test при выборе не используется.

Общая модель: {cfg['epochs_general']} эпох, lr={cfg['learning_rate']}; эксперт: {cfg['epochs_expert']} эпох,
lr={cfg['expert_learning_rate']}. AdamW, cosine decay, warmup 10%, batch {cfg['batch_size']},
accumulation {cfg['accumulate_grad_batches']}, FP32, Tesla V100 32 GB.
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
/share/dataset/test/{{crowd,farfield}}/manifest.jsonl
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
Снимки среды: `environment-cpu.txt` и `runs/*/environment.txt`; это аудит фактической среды,
а не переносимые lock-файлы. CUDA CTC backward не гарантирует битовую воспроизводимость.

## Ограничения

ID дикторов/книг недоступны; speaker-disjoint разбиение не гарантировано.
Состав предобучения неизвестен: test отложен только от данного дообучения.
Короткая выборка мала и не является отдельным корпусом голосовых команд.
Командная часть задания из пяти студентов не подтверждена.
Происхождение данных: [data_provenance.json](data_provenance.json).
Условия использования сторонних корпусов и исходной модели определяются их правообладателями.
"""
    (ROOT/'README.md').write_text(body)

if __name__=='__main__': main()
