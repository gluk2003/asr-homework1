"""Технические тесты на синтетических сигналах; это не эксперименты с речью."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import soundfile as sf
import sentencepiece as spm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asr_hw import normalize_text, metrics, prepare, train_tokenizer, specialize, read_jsonl, write_jsonl, group_split


def short_fixture(tmp_path):
    data = tmp_path/'general'
    for split, word in [('train', 'один'), ('val', 'два'), ('test', 'три')]:
        rows = []
        for i, (duration, count) in enumerate([(3.0, 5), (3.0001, 5), (2.0, 6), (0.5, 1)]):
            rows.append(dict(audio_filepath=f'/immutable/{split}_{i}.wav',
                             text=' '.join([word]*count), duration=duration,
                             source='sova' if i==0 else 'golos', split=split,
                             audio_sha256=f'{split}_{i}', group_id=f'{split}_{i}'))
        write_jsonl(data/f'{split}.jsonl', rows)
    return data


def test_short_phrases_select_whole_utterances_without_reading_or_cropping_audio(tmp_path):
    data=short_fixture(tmp_path); out=tmp_path/'short'
    report=specialize(data,out,'short_phrases',max_duration=3.0,max_words=5)
    for split in ['train','val','test']:
        original=read_jsonl(data/f'{split}.jsonl')
        actual=read_jsonl(out/f'{split}.jsonl')
        assert actual == [dict(original[i],expert='short_phrases') for i in [0,3]]
        assert report[split]['records']==2
        assert report[split]['sources']=={'sova':1,'golos':1}
    assert not (out/'audio').exists()


def test_short_phrases_reject_cross_split_leakage(tmp_path):
    data=short_fixture(tmp_path)
    train=read_jsonl(data/'train.jsonl'); val=read_jsonl(data/'val.jsonl')
    val[0]['audio_sha256']=train[0]['audio_sha256']
    write_jsonl(data/'val.jsonl',val)
    with pytest.raises(ValueError,match='Утечка'):
        specialize(data,tmp_path/'short','short_phrases')
    assert not (tmp_path/'short').exists()


def test_short_phrases_reject_empty_split(tmp_path):
    data=short_fixture(tmp_path)
    with pytest.raises(ValueError,match='нет коротких фраз'):
        specialize(data,tmp_path/'short','short_phrases',max_duration=.1)


@pytest.mark.parametrize('before,after', [
    ('  ПРИВЕТ, мир! ', 'привет мир'), ('Ёжик — под ёлкой.', 'ежик под елкой'),
    ('Кто-нибудь\nпридёт?', 'кто нибудь придет'), ('да\u00a0да', 'да да')])
def test_normalize(before, after):
    assert normalize_text(before) == after


@pytest.mark.parametrize('text', ['123 рубля', 'hello мир', '[шум] привет', '', 'слово ★'])
def test_ambiguous_text_rejected(text):
    with pytest.raises(ValueError):
        normalize_text(text)


def test_metric_counts_and_weighting():
    result = metrics(['один два три', 'четыре пять'], ['один семь три', 'четыре'])
    assert result['wer'] == .4
    assert result['substitutions'] == 1 and result['deletions'] == 1
    assert result['sentence_accuracy'] == 0
    assert metrics(['да'], ['да да да'])['wer'] == 2  # WER не ограничивается единицей
    assert metrics(['да'], [''])['deletions'] == 1
    assert metrics(['привет мир'], ['привет мир'])['cer'] == 0


@pytest.fixture
def fixture_data(tmp_path):
    cfg = json.loads((Path(__file__).resolve().parents[1]/'config.json').read_text())
    cfg.update(student_id='synthetic-test-only', vocab_size=64, quarantine_audio_conflicts=False)
    rows = []
    texts = ['абвгдежзийклмнопрстуфхцчшщъыьэюя съешь еще этих мягких французских булок да выпей чаю щука подъезд привет мир сегодня хорошая погода', 'система распознает русскую речь',
             'быстрый поезд прибывает на станцию', 'мама читает интересную книгу',
             'открой окно и включи свет', 'проверка качества обработки звука']
    for i, (source, split) in enumerate((s,p) for s in ['sova','golos'] for p in ['train','val','test']):
        sr = 22050
        t = np.arange(sr * 3) / sr
        x = .15 * np.sin(2*np.pi*(170+i*31)*t)
        path = tmp_path/f'{i}.wav'
        sf.write(path, np.stack([x,x*.8],axis=1), sr)
        rows.append(dict(audio_filepath=str(path), text=texts[i], source=source,
                         speaker_id=f'synthetic_{i}', split=split))
    write_jsonl(tmp_path/'input.jsonl',rows)
    return tmp_path, cfg, rows


def test_prepare_tokenizer_and_expert(fixture_data):
    root,cfg,rows=fixture_data
    stats=prepare([root/'input.jsonl'], root/'prepared', cfg)
    assert stats['train']['sources'] == {'sova':1,'golos':1}
    for split in ['train','val','test']:
        for row in read_jsonl(root/'prepared'/f'{split}.jsonl'):
            info=sf.info(row['audio_filepath'])
            assert info.samplerate == 16000 and info.channels == 1 and info.subtype == 'PCM_16'
            assert info.frames/16000 == row['duration']
    report=train_tokenizer(root/'prepared/train.jsonl',root/'prepared/val.jsonl',root/'tokenizer',cfg)
    assert report['vocab_size_including_unk'] == 64
    assert report['val']['roundtrip_errors'] == 0
    sp=spm.SentencePieceProcessor(model_file=str(root/'tokenizer/tokenizer.model'))
    assert sp.decode(sp.encode('съешь еще этих мягких французских булок')) == 'съешь еще этих мягких французских булок'
    for expert in ['noise','telephone']:
        specialize(root/'prepared',root/expert,expert)
        for split in ['train','val','test']:
            before=read_jsonl(root/'prepared'/f'{split}.jsonl')
            after=read_jsonl(root/expert/f'{split}.jsonl')
            assert [r['group_id'] for r in before] == [r['group_id'] for r in after]
            assert [r['text'] for r in before] == [r['text'] for r in after]
            for b,a in zip(before,after):
                assert sf.info(b['audio_filepath']).frames == sf.info(a['audio_filepath']).frames


def test_speaker_leak_fails(fixture_data):
    root,cfg,rows=fixture_data
    rows[1]['speaker_id']=rows[0]['speaker_id']
    write_jsonl(root/'input.jsonl',rows)
    with pytest.raises(RuntimeError, match='Утечка группы'):
        prepare([root/'input.jsonl'],root/'prepared',cfg)


def test_audio_duplicate_leak_fails(fixture_data):
    root,cfg,rows=fixture_data
    rows[1].update(audio_filepath=rows[0]['audio_filepath'],text=rows[0]['text'])
    write_jsonl(root/'input.jsonl',rows)
    with pytest.raises(RuntimeError, match='Дубликат аудио'):
        prepare([root/'input.jsonl'],root/'prepared',cfg)


def test_silence_and_long_audio_rejected(fixture_data):
    root,cfg,rows=fixture_data
    sf.write(root/'silent.wav',np.zeros(16000),16000)
    sf.write(root/'long.wav',np.zeros(16000*21),16000)
    for name in ['silent','long']:
        rows.append(dict(rows[0],audio_filepath=str(root/f'{name}.wav')))
    write_jsonl(root/'input.jsonl',rows)
    stats=prepare([root/'input.jsonl'],root/'prepared',cfg)
    assert stats['rejected']==2
    reasons=' '.join(r['reason'] for r in read_jsonl(root/'prepared/rejected.jsonl'))
    assert 'silence' in reasons and 'duration' in reasons


def test_split_deterministic():
    assert group_split('sova:speaker1',2026)==group_split('sova:speaker1',2026)


def test_missing_train_letters_fail_cleanly(fixture_data):
    root,cfg,rows=fixture_data
    write_jsonl(root/'tiny-train.jsonl',[dict(rows[0],text='мама мыла раму')])
    write_jsonl(root/'tiny-val.jsonl',[dict(rows[1],text='привет мир')])
    with pytest.raises(ValueError,match='В train отсутствуют буквы'):
        train_tokenizer(root/'tiny-train.jsonl',root/'tiny-val.jsonl',root/'tokenizer',cfg)


def test_conflicting_audio_quarantines_both(fixture_data):
    root,cfg,rows=fixture_data
    cfg['quarantine_audio_conflicts']=True
    rows[1]['audio_filepath']=rows[0]['audio_filepath']
    write_jsonl(root/'input.jsonl',rows)
    with pytest.raises(ValueError,match='нужны пригодные записи'):
        prepare([root/'input.jsonl'],root/'prepared',cfg)
    rejected=read_jsonl(root/'prepared/rejected.jsonl')
    assert len(rejected)==2
    for split in ['train','val','test']:
        accepted=read_jsonl(root/'prepared'/f'{split}.jsonl')
        assert not any(r['text'] in [rows[0]['text'],rows[1]['text']] for r in accepted)
