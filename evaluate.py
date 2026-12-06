"""Оценка сохраненной .nemo на неизменном test, по корпусам и по записям."""
import argparse
from collections import defaultdict
from pathlib import Path

from asr_hw import read_jsonl, write_json, write_jsonl, metrics
from train import transcribe_texts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', required=True); p.add_argument('--manifest', required=True)
    p.add_argument('--out', required=True); p.add_argument('--batch-size', type=int, default=8)
    a = p.parse_args()
    import torch
    from nemo.collections.asr.models import EncDecCTCModelBPE
    rows = read_jsonl(a.manifest)
    if not rows or any(r['split'] != 'test' for r in rows):
        raise ValueError('Оценивать нужно непустую test выборку')
    out = Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Результаты уже есть; выберите новую папку')
    model = EncDecCTCModelBPE.restore_from(a.model, map_location='cpu')
    model.to('cuda' if torch.cuda.is_available() else 'cpu').eval()
    with torch.inference_mode():
        hypotheses = transcribe_texts(model, rows, a.batch_size)
    predictions = [dict(r, prediction=h, **metrics([r['text']], [h])) for r,h in zip(rows,hypotheses)]
    write_jsonl(out/'predictions.jsonl', predictions)
    by_source = defaultdict(list)
    for row in predictions:
        by_source[row['source']].append(row)
    result = {'overall': metrics([r['text'] for r in rows], hypotheses),
              'by_source': {source: metrics([r['text'] for r in items], [r['prediction'] for r in items])
                            for source,items in by_source.items()},
              'model': str(Path(a.model).resolve()), 'manifest': str(Path(a.manifest).resolve())}
    write_json(out/'metrics.json', result)
    # Лучшие и худшие примеры полезны для анализа; полная выборка сохраняется выше.
    ranked = sorted(predictions, key=lambda x:x['wer'])
    write_json(out/'examples.json', {'best': ranked[:5], 'worst': ranked[-5:]})
    print(result)


if __name__ == '__main__':
    main()
