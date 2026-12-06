"""Явный адаптер исходных JSONL/TSV-манифестов без угадывания полей/дикторов.

Пример: python import_manifest.py raw.jsonl --source golos --audio-root /data/golos
--path-field audio_filepath --text-field text --group-field speaker_id --out golos.jsonl
"""
import argparse
import csv
from pathlib import Path
from asr_hw import read_jsonl, write_jsonl


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input'); p.add_argument('--format',choices=['jsonl','tsv'],default='jsonl')
    p.add_argument('--source', choices=['sova','golos'], required=True)
    p.add_argument('--audio-root',required=True); p.add_argument('--path-field',default='audio_filepath')
    p.add_argument('--text-field',default='text'); p.add_argument('--group-field',required=True)
    p.add_argument('--split',choices=['train','val','test']); p.add_argument('--out',required=True)
    a=p.parse_args()
    if a.format=='jsonl': rows=read_jsonl(a.input)
    else:
        with open(a.input,encoding='utf-8') as f: rows=list(csv.DictReader(f,delimiter='\t'))
    output=[]
    for row in rows:
        group=row[a.group_field]
        if group is None or str(group).strip()=='': raise ValueError('Пустой ID группы')
        path=Path(row[a.path_field])
        path=path if path.is_absolute() else Path(a.audio_root).resolve()/path
        if not path.is_file(): raise FileNotFoundError(path)
        result=dict(audio_filepath=str(path),text=row[a.text_field],source=a.source,group_id=str(group))
        split=a.split or row.get('split')
        if split: result['split']=split
        output.append(result)
    write_jsonl(a.out,output)
    print(f'Импортировано {len(output)} строк; аудио еще не прошло QC.')


if __name__=='__main__': main()
