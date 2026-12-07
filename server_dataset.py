"""Выборка из общих учебных корпусов сервера №2. Ничего не меняет в /share.

В исходной разметке нет speaker_id. Группируем одинаковые нормализованные тексты;
это НЕ speaker-disjoint разбиение. Сохраняем официальный test Golos отдельно.
"""
import json
from pathlib import Path
import random
from collections import Counter
from asr_hw import normalize_text, digest, group_split, write_jsonl, write_json, prepare, train_tokenizer

ROOT=Path(__file__).resolve().parent

def sample(path, source, n_train=2000, n_val=150, n_test=150):
    rng=random.Random(2026)
    rows=[]
    with open(path,encoding='utf-8') as f:
        for line in f:
            r=json.loads(line)
            if not .5 <= float(r['duration']) <= 16: continue
            try: text=normalize_text(r['text'])
            except ValueError: continue
            if len(text.split())<2: continue
            r['text']=text
            rows.append(r)
    rng.shuffle(rows)
    target={'train':n_train,'val':n_val,'test':n_test}
    counts=Counter(); selected=[]; seen=set()
    for r in rows:
        key=digest(r['text'])
        if key in seen: continue
        seen.add(key)
        split=group_split(key,2026)
        if source=='golos' and split=='test': split='train'
        if counts[split]>=target[split]: continue
        path = r['audio_filepath']
        if source=='sova': path=path.replace('/root/dataset/sova/','/share/sova/')
        else: path=str(Path('/share/dataset/train')/path)
        selected.append(dict(audio_filepath=path,text=r['text'],source=source,
                             group_id='text_'+key,split=split,original_id=r.get('id',Path(path).stem)))
        counts[split]+=1
        if all(counts[s]>=target[s] for s in ('train','val') if source=='golos') and source=='golos': break
        if source=='sova' and all(counts[s]>=target[s] for s in target): break
    if source=='golos':
        candidates=[]
        for domain in ['crowd','farfield']:
            p=Path('/share/dataset/test')/domain/'manifest.jsonl'
            with p.open() as f:
                for line in f:
                    r=json.loads(line)
                    if not .5<=r['duration']<=16: continue
                    try: text=normalize_text(r['text'])
                    except ValueError: continue
                    candidates.append(dict(audio_filepath=str(p.parent/r['audio_filepath']),text=text,
                                           source='golos',group_id='text_'+digest(text),split='test',domain=domain))
        rng.shuffle(candidates)
        test=[]; test_texts=set()
        for r in candidates:
            if r['text'] not in test_texts:
                test.append(r);test_texts.add(r['text'])
            if len(test)==n_test: break
        selected=[r for r in selected if r['text'] not in test_texts]+test
    return selected

if __name__=='__main__':
    cfg=json.loads((ROOT/'config.json').read_text())
    sova=sample('/share/sova/sova3_man.json','sova')
    golos=sample('/share/dataset/train/10hours.jsonl','golos')
    # Удаляем одинаковые тексты разных источников, чтобы не пересекались split.
    texts={}; merged=[]
    for r in sorted(sova+golos,key=lambda r: {'test':0,'val':1,'train':2}[r['split']]):
        if r['text'] in texts: continue
        texts[r['text']]=r['split'];merged.append(r)
    write_jsonl(ROOT/'server_input.jsonl',merged)
    write_json(ROOT/'data_provenance.json',{
        'sova':'/share/sova/sova3_man.json', 'golos':'/share/dataset/train/10hours.jsonl',
        'test_golos':'official test crowd + farfield subset', 'seed':2026,
        'selection':'random permutation of duration/text-eligible rows; one occurrence of each text',
        'grouping':'normalized transcript hash; speaker identities unavailable',
        'limitations':['No proven speaker independence','SOVA parent book/recording IDs unavailable',
                        'Pretrained checkpoint may have seen these corpora; test is held out only from this fine-tuning'],
        'requested_maximum_per_source':{'train':2000,'val':150,'test':150}})
    stats=prepare([ROOT/'server_input.jsonl'],ROOT/'data/general',cfg)
    print(json.dumps(stats,ensure_ascii=False,indent=2),flush=True)
    report=train_tokenizer(ROOT/'data/general/train.jsonl',ROOT/'data/general/val.jsonl',ROOT/'tokenizer',cfg)
    ablation=train_tokenizer(ROOT/'data/general/train.jsonl',ROOT/'data/general/val.jsonl',
                             ROOT/'tokenizer_ablation/max4',dict(cfg,max_sentencepiece_length=4))
    write_json(ROOT/'tokenizer/parameter_comparison.json',{'max4':ablation['val'],'max12':report['val']})
    print('TOKENIZER',report['vocab_size_including_unk'],report['val'],flush=True)
