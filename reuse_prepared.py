"""Повторно использует прошедшие QC аудио из предыдущего опыта, до CTC-фильтра.

Аудио связывается hard link (при разных дисках копируется); манифесты независимы.
Исходная папка не изменяется. Альтернатива: server_dataset.py с исходными корпусами.
"""
from pathlib import Path
import argparse
import json
import os
import shutil
from asr_hw import read_jsonl, write_jsonl, write_json, train_tokenizer

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source')
    args=parser.parse_args()
    source=Path(args.source).resolve()
    target=ROOT/'data/general'
    if target.exists():
        raise FileExistsError('Используйте новую папку эксперимента')
    cfg=json.loads((ROOT/'config.json').read_text())
    def link_or_copy(src,dst):
        try: os.link(src,dst)
        except OSError: shutil.copy2(src,dst)
    shutil.copytree(source/'data/general/audio',target/'audio',copy_function=link_or_copy)
    for split in ['train','val','test']:
        name=f'{split}.before_ctc.jsonl' if split!='test' else 'test.jsonl'
        records=read_jsonl(source/'data/general'/name)
        for r in records:
            r['audio_filepath']=str(target/'audio'/Path(r['audio_filepath']).name)
        write_jsonl(target/f'{split}.jsonl',records)
    stats=json.loads((source/'data/general/stats.json').read_text())
    stats['config']=cfg
    write_json(target/'stats.json',stats)
    shutil.copy2(source/'data/general/rejected.jsonl',target/'rejected.jsonl')
    shutil.copy2(source/'server_input.jsonl',ROOT/'server_input.jsonl')
    provenance=json.loads((source/'data_provenance.json').read_text())
    provenance.pop('limitations',None)
    provenance['grouping']='normalized transcript hash'
    provenance['prepared_audio_reused_from']=str(source)
    provenance['reuse_note']='Same QC audio and split; restored pre-CTC train/val. New tokenizer and CTC filtering.'
    write_json(ROOT/'data_provenance.json',provenance)
    report=train_tokenizer(target/'train.jsonl',target/'val.jsonl',ROOT/'tokenizer',cfg)
    alternative=dict(cfg,max_sentencepiece_length=4)
    comparison=train_tokenizer(target/'train.jsonl',target/'val.jsonl',ROOT/'tokenizer_ablation/max4',alternative)
    write_json(ROOT/'tokenizer/parameter_comparison.json',{'max4':comparison['val'],'max12':report['val']})
    print('Prepared BPE',report['vocab_size_including_unk'],flush=True)


if __name__=='__main__': main()
