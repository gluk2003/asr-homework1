"""ДЗ 1: подготовка аудио, индивидуальный SentencePiece и метрики.

Вход: JSONL с audio_filepath, text, source (sova/golos), speaker_id
или group_id (единая исходная запись), split (train/val/test).
Пути отсчитываются от manifest или от явно заданного audio_root.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from math import gcd
from pathlib import Path
import re
import unicodedata

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly, butter, sosfilt


def read_jsonl(path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def normalize_text(text):
    """Одна политика для train, reference и hypothesis; неоднозначности не угадываем."""
    text = unicodedata.normalize('NFKC', str(text)).lower().replace('ё', 'е')
    if re.search(r'[0-9a-z]', text):
        raise ValueError('digits_or_latin: требуется проверенная русская транскрипция')
    # Нельзя молча удалять шумовые теги вместе с произнесенным текстом.
    if re.search(r'[\[\]<>\{\}]', text):
        raise ValueError('annotation_tag: нужна ручная проверка')
    text = ''.join(' ' if unicodedata.category(c).startswith('P') else c for c in text)
    text = re.sub(r'\s+', ' ', text).strip()
    if not text or re.search(r'[^а-я ]', text):
        raise ValueError('empty_or_unsupported_text')
    return text


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def group_split(group, seed):
    u = int(digest(f'{seed}:{group}')[:16], 16) / 2**64
    return 'test' if u < .1 else 'val' if u < .2 else 'train'


def prepare(manifests, out_dir, cfg, audio_root=None):
    """Групповое разбиение, защита от утечки и строгий QC без обрезки транскрипций."""
    out = Path(out_dir).resolve()
    if (out / 'stats.json').exists():
        raise FileExistsError(f'{out}: уже подготовлен; используйте новую папку')
    audio_dir = out / 'audio'
    audio_dir.mkdir(parents=True, exist_ok=True)
    accepted, rejected, seen_audio, seen_groups = [], [], {}, {}
    bad_audio = set()
    sr_target = cfg['sample_rate']
    for manifest in manifests:
        base = Path(audio_root).resolve() if audio_root else Path(manifest).resolve().parent
        for index, row in enumerate(read_jsonl(manifest)):
            context = {'manifest': str(manifest), 'line': index + 1}
            try:
                source = row['source'].lower()
                if source not in ('sova', 'golos'):
                    raise ValueError('source должен быть sova или golos')
                group = row.get('speaker_id') or row.get('group_id')
                if group is None or str(group).strip() == '':
                    raise ValueError('Нужен speaker_id или group_id исходной записи')
                group = f'{source}:{group}'
                split = row.get('split') or group_split(group, cfg['seed'])
                if split not in ('train', 'val', 'test'):
                    raise ValueError('invalid_split')
                if group in seen_groups and seen_groups[group] != split:
                    raise RuntimeError(f'Утечка группы {group}: разные split')
                text = normalize_text(row['text'])
                path = Path(row['audio_filepath'])
                path = path if path.is_absolute() else base / path
                info = sf.info(path)
                # Длительность считаем по сэмплам, не доверяем полю duration.
                if not cfg['min_duration'] <= info.frames / info.samplerate <= cfg['max_duration']:
                    raise ValueError('duration_out_of_range')
                x, sr = sf.read(path, dtype='float32', always_2d=True)
                if not np.isfinite(x).all():
                    raise ValueError('nonfinite_audio')
                if np.mean(np.abs(x) >= .999) > .01:
                    raise ValueError('clipping_more_than_1pct')
                x = x.mean(axis=1)
                x = x - x.mean()
                if np.sqrt(np.mean(x.astype('float64') ** 2)) < 1e-4:
                    raise ValueError('silence_or_too_quiet')
                if sr != sr_target:
                    divisor = gcd(sr, sr_target)
                    x = resample_poly(x, sr_target // divisor, sr // divisor).astype('float32')
                # Только ослабляем пик; тихие записи не усиливаем вместе с шумом.
                x /= max(1., float(np.max(np.abs(x))) / .95)
                pcm = np.round(np.clip(x, -1, 1) * 32767).astype('<i2')
                audio_hash = hashlib.sha256(pcm.tobytes()).hexdigest()
                if audio_hash in bad_audio:
                    raise ValueError('quarantined_conflicting_audio')
                if audio_hash in seen_audio:
                    previous = seen_audio[audio_hash]
                    if cfg.get('quarantine_audio_conflicts') and (previous['text'] != text or previous['split'] != split):
                        bad_audio.add(audio_hash)
                        accepted.remove(previous)
                        rejected.append({'reason':'quarantined_conflicting_audio_previous','input':previous})
                        raise ValueError('quarantined_conflicting_audio')
                    if previous['text'] != text:
                        raise RuntimeError('Одинаковое аудио с разными транскрипциями')
                    if previous['split'] != split:
                        raise RuntimeError('Дубликат аудио пересекает train/val/test')
                    raise ValueError('duplicate_audio')
                target = audio_dir / f'{audio_hash}.wav'
                sf.write(target, pcm, sr_target, subtype='PCM_16')
                clean = dict(audio_filepath=str(target), text=text, duration=len(pcm) / sr_target,
                             source=source, group_id=group, split=split, audio_sha256=audio_hash)
                accepted.append(clean)
                seen_audio[audio_hash] = clean
                seen_groups[group] = split
            except (ValueError, KeyError, OSError, sf.LibsndfileError) as e:
                rejected.append(dict(**context, reason=str(e), input=row))
    write_jsonl(out / 'rejected.jsonl', rejected)
    counts = {}
    for split in ('train', 'val', 'test'):
        subset = [r for r in accepted if r['split'] == split]
        write_jsonl(out / f'{split}.jsonl', subset)
        counts[split] = {'records': len(subset), 'hours': sum(r['duration'] for r in subset) / 3600,
                         'sources': dict(Counter(r['source'] for r in subset)),
                         'groups': len({r['group_id'] for r in subset})}
    texts = defaultdict(set)
    for r in accepted:
        texts[r['text']].add(r['split'])
    counts['text_overlap_across_splits'] = sum(len(v) > 1 for v in texts.values())
    counts['rejected'] = len(rejected)
    counts['rejection_reasons'] = dict(Counter(r['reason'] for r in rejected))
    counts['note'] = 'Группы заданы входным манифестом; их смысл и ограничения указаны в data_provenance.json. SNR/разметку проверяют вручную.'
    counts['config'] = cfg
    write_json(out / 'stats.json', counts)
    # Отчет сохраняется и при нехватке данных, но обучение не должно продолжаться.
    for split in ('train', 'val', 'test'):
        if set(counts[split]['sources']) != {'sova', 'golos'}:
            raise ValueError(f'{split}: нужны пригодные записи из обоих датасетов; см. stats.json')
    return counts


def train_tokenizer(train_manifest, val_manifest, out_dir, cfg):
    import sentencepiece as spm
    size, student = cfg.get('vocab_size'), cfg.get('student_id')
    if not isinstance(size, int) or isinstance(size, bool) or size < 35 or not student:
        raise ValueError('Укажите student_id и vocab_size из таблицы (не менее алфавита + <unk>)')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, val = read_jsonl(train_manifest), read_jsonl(val_manifest)
    if not train or not val or any(r.get('split') != 'train' for r in train):
        raise ValueError('Токенизатор обучается исключительно на непустой train выборке')
    # Уникальный порядок корпуса закреплен ФИО/ID. Он сам по себе не доказывает
    # уникальность среди студентов; для нее нужна таблица распределения.
    texts = [normalize_text(r['text']) for r in train]
    alphabet = 'абвгдежзийклмнопрстуфхцчшщъыьэюя'
    missing = set(alphabet) - set(''.join(texts))
    if missing:
        raise ValueError('В train отсутствуют буквы: ' + ''.join(sorted(missing)) +
                         '. Расширьте настоящий train-корпус; не добавляйте test.')
    texts.sort(key=lambda t: digest(f'{student}:{cfg["seed"]}:{t}'))
    corpus = out / 'corpus.txt'
    corpus.write_text('\n'.join(texts) + '\n', encoding='utf-8')
    spm.SentencePieceTrainer.train(
        input=str(corpus), model_prefix=str(out / 'tokenizer'),
        model_type=cfg['tokenizer_type'], vocab_size=size, character_coverage=1.0,
        required_chars='абвгдежзийклмнопрстуфхцчшщъыьэюя',
        normalization_rule_name='identity', split_by_whitespace=True,
        max_sentencepiece_length=cfg['max_sentencepiece_length'],
        unk_id=0, bos_id=-1, eos_id=-1, pad_id=-1,
        hard_vocab_limit=True, shuffle_input_sentence=False,
        input_sentence_size=0, num_threads=1,
    )
    sp = spm.SentencePieceProcessor(model_file=str(out / 'tokenizer.model'))
    assert sp.get_piece_size() == size
    (out / 'vocab.txt').write_text('\n'.join(sp.id_to_piece(i) for i in range(size)) + '\n', encoding='utf-8')
    reports = {}
    for label, rows in [('train', train), ('val', val)]:
        ids = [sp.encode(r['text']) for r in rows]
        unknown = sum(tokens.count(sp.unk_id()) for tokens in ids)
        errors = sum(sp.decode(tokens) != row['text'] for tokens, row in zip(ids, rows))
        reports[label] = {'records': len(rows), 'unknown_tokens': unknown,
                          'unknown_rate': unknown / max(1, sum(map(len, ids))),
                          'roundtrip_errors': errors,
                          'tokens_per_word': sum(map(len, ids)) / max(1, sum(len(r['text'].split()) for r in rows))}
        if errors or unknown:
            raise RuntimeError(f'{label}: неизвестные токены или нарушен encode/decode')
    reports.update({'vocab_size_including_unk': size, 'ctc_classes_including_blank': size + 1,
                    'config': cfg, 'corpus_sha256': hashlib.sha256(corpus.read_bytes()).hexdigest(),
                    'model_sha256': hashlib.sha256((out / 'tokenizer.model').read_bytes()).hexdigest(),
                    'examples': [{'text': r['text'], 'pieces': sp.encode(r['text'], out_type=str)} for r in val[:10]]})
    write_json(out / 'report.json', reports)
    return reports


def edit_counts(reference, hypothesis):
    """Расстояние Левенштейна + S/D/I с детерминированным разрешением равенств."""
    prev = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, a in enumerate(reference, 1):
        cur = [(i, 0, i, 0)]
        for j, b in enumerate(hypothesis, 1):
            if a == b:
                cur.append(prev[j-1])
            else:
                p, d, ins = prev[j-1], prev[j], cur[j-1]
                cur.append(min((p[0]+1,p[1]+1,p[2],p[3]),
                               (d[0]+1,d[1],d[2]+1,d[3]),
                               (ins[0]+1,ins[1],ins[2],ins[3]+1)))
        prev = cur
    _, substitutions, deletions, insertions = prev[-1]
    return substitutions, deletions, insertions


def metrics(references, hypotheses):
    if not references or len(references) != len(hypotheses):
        raise ValueError('Нужны непустые равные списки reference и hypothesis')
    s = d = i = words = char_errors = chars = exact = 0
    for ref, hyp in zip(references, hypotheses):
        if not ref.strip():
            raise ValueError('Пустой reference')
        ds, dd, di = edit_counts(ref.split(), hyp.split())
        s += ds; d += dd; i += di; words += len(ref.split())
        ref_chars, hyp_chars = ref.replace(' ', ''), hyp.replace(' ', '')
        char_errors += sum(edit_counts(ref_chars, hyp_chars)); chars += len(ref_chars)
        exact += ref == hyp
    return {'wer': (s+d+i)/words, 'cer': char_errors/chars,
            'sentence_accuracy': exact/len(references), 'word_accuracy': 1-(s+d+i)/words,
            'substitutions': s, 'deletions': d, 'insertions': i, 'reference_words': words,
            'records': len(references)}


def select_short_phrases(data_dir, out_dir, max_duration=3.0, max_words=5):
    """Выбирает целые короткие записи из каждого split без обрезки или аугментации."""
    if not np.isfinite(max_duration) or max_duration <= 0:
        raise ValueError('max_duration должен быть положительным и конечным')
    if not isinstance(max_words, int) or isinstance(max_words, bool) or max_words < 1:
        raise ValueError('max_words должен быть положительным целым')
    out = Path(out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Папка эксперта уже непустая: {out}')
    selected, reports, seen = {}, {}, {}
    for split in ('train', 'val', 'test'):
        rows = read_jsonl(Path(data_dir) / f'{split}.jsonl')
        subset = [r for r in rows if 0 < r['duration'] <= max_duration
                  and 1 <= len(r['text'].split()) <= max_words]
        if not subset:
            raise ValueError(f'{split}: нет коротких фраз по заданным порогам')
        for r in subset:
            for key, value in [('audio', r['audio_sha256']), ('text', normalize_text(r['text'])),
                               ('group', r['group_id'])]:
                identity = (key, value)
                if identity in seen and seen[identity] != split:
                    raise ValueError(f'Утечка {key} между split')
                seen[identity] = split
            if r.get('split') != split:
                raise ValueError('Поле split не соответствует манифесту')
        selected[split] = [dict(r, expert='short_phrases') for r in subset]
        reports[split] = {'records': len(subset), 'input_records': len(rows),
                         'hours': sum(r['duration'] for r in subset)/3600,
                         'sources': dict(Counter(r['source'] for r in subset)),
                         'max_duration': max(r['duration'] for r in subset),
                         'max_words': max(len(r['text'].split()) for r in subset)}
    for split, subset in selected.items():
        write_jsonl(out/f'{split}.jsonl', subset)
    reports.update(expert='short_phrases', max_duration=max_duration, max_words=max_words,
                   selection='Whole utterances only; original audio, transcript and split preserved',
                   criterion_source='Operational definition chosen before training; no numeric threshold found in course materials')
    write_json(out/'selection.json', reports)
    return reports


def specialize(data_dir, out_dir, expert, seed=2026, max_duration=3.0, max_words=5):
    """Подбор данных или аугментация для выбранной специализации."""
    if expert == 'short_phrases':
        return select_short_phrases(data_dir, out_dir, max_duration, max_words)
    if expert not in ('noise', 'telephone'):
        raise ValueError('Реализованы short_phrases, noise и telephone')
    out = Path(out_dir).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'Папка эксперта уже непустая: {out}')
    (out/'audio').mkdir(parents=True, exist_ok=True)
    reports = {}
    for split in ('train', 'val', 'test'):
        augmented = []
        for row in read_jsonl(Path(data_dir) / f'{split}.jsonl'):
            x, sr = sf.read(row['audio_filepath'], dtype='float32')
            file_seed = int(digest(f'{seed}:{split}:{row["audio_sha256"]}')[:16], 16)
            rng = np.random.default_rng(file_seed)
            snr = float(rng.uniform(5, 20))
            if expert == 'telephone':
                x = sosfilt(butter(6, [300, 3400], fs=sr, btype='bandpass', output='sos'), x)
                x = resample_poly(resample_poly(x, 1, 2), 2, 1)[:len(x)]
                # 8 бит mu-law, возвращаем линейное PCM для NeMo.
                y = np.sign(x) * np.log1p(255*np.abs(x)) / np.log(256)
                y = (np.round((y+1)*127.5)/127.5)-1
                x = np.sign(y) * np.expm1(np.abs(y)*np.log(256))/255
            else:
                noise = rng.normal(size=len(x))
                noise *= np.sqrt(np.mean(x*x)) / (np.sqrt(np.mean(noise*noise))*10**(snr/20))
                x = x + noise
            x /= max(1., float(np.max(np.abs(x))) / .95)
            target = out / 'audio' / f'{split}_{row["audio_sha256"]}.wav'
            sf.write(target, x, sr, subtype='PCM_16')
            augmented.append(dict(row, audio_filepath=str(target), expert=expert,
                                  augmentation_seed=file_seed, augmentation_snr_db=snr if expert=='noise' else None))
        write_jsonl(out/f'{split}.jsonl', augmented)
        reports[split] = len(augmented)
    reports.update(expert=expert, seed=seed, evaluation='Синтетическое искажение; не доказательство качества на реальных записях домена')
    write_json(out/'augmentation.json', reports)
    return reports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('prepare')
    q.add_argument('manifests', nargs='+'); q.add_argument('--out', required=True)
    q.add_argument('--audio-root'); q.add_argument('--config', default='config.json')
    q = sub.add_parser('tokenizer')
    q.add_argument('--train', required=True); q.add_argument('--val', required=True)
    q.add_argument('--out', required=True); q.add_argument('--config', default='config.json')
    q = sub.add_parser('specialize')
    q.add_argument('--data', required=True); q.add_argument('--out', required=True)
    q.add_argument('--expert', required=True); q.add_argument('--seed', type=int, default=2026)
    q.add_argument('--max-duration', type=float, default=3.0)
    q.add_argument('--max-words', type=int, default=5)
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text()) if hasattr(a, 'config') else None
    if a.command == 'prepare': result = prepare(a.manifests, a.out, cfg, a.audio_root)
    elif a.command == 'tokenizer': result = train_tokenizer(a.train, a.val, a.out, cfg)
    else: result = specialize(a.data, a.out, a.expert, a.seed, a.max_duration, a.max_words)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
