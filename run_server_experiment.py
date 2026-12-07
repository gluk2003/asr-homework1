"""Полный запуск на сервере; этапы и ошибки фиксируются в experiment_status.json."""
from pathlib import Path
import datetime
import json
import subprocess
import sys
import traceback

from asr_hw import read_jsonl,write_jsonl,write_json

ROOT=Path(__file__).resolve().parent
PRETRAINED='/share/asr/FastConformer-Hybrid-TDT-CTC-BPE.nemo'


def status(stage, state, **extra):
    write_json(ROOT/'experiment_status.json',dict(stage=stage,state=state,
        updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra))


def run(stage,*args):
    status(stage,'running')
    print('START',stage,flush=True)
    with (ROOT/f'{stage}.log').open('w') as log:
        subprocess.run([sys.executable,'-u',*map(str,args)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,check=True)
    print('DONE',stage,flush=True)


def filter_ctc():
    if (ROOT/'data/general/ctc_filter.json').exists(): return
    import sentencepiece as spm
    sp=spm.SentencePieceProcessor(model_file=str(ROOT/'tokenizer/tokenizer.model'))
    rejected=[]; report={}
    for split in ['train','val']:
        path=ROOT/'data/general'/f'{split}.jsonl'
        rows=read_jsonl(path); good=[]
        for r in rows:
            ids=sp.encode(r['text'])
            required=len(ids)+sum(a==b for a,b in zip(ids,ids[1:]))
            if required>int(r['duration']*16000)//1280:
                rejected.append(dict(r,reason='insufficient_ctc_frames',required=required))
            else: good.append(r)
        write_jsonl(path.with_suffix('.before_ctc.jsonl'),rows)
        write_jsonl(path,good)
        report[split]={'before':len(rows),'after':len(good)}
    write_jsonl(ROOT/'data/general/ctc_rejected.jsonl',rejected)
    write_json(ROOT/'data/general/ctc_filter.json',report)


if __name__=='__main__':
    try:
        cfg = json.loads((ROOT/'config.json').read_text())
        filter_ctc()
        common=['--tokenizer','tokenizer','--train-last-layers','2']
        run('smoke','train.py','--data','data/general','--out','runs/smoke',
            '--pretrained',PRETRAINED,'--smoke',*common)
        run('general_train','train.py','--data','data/general','--out','runs/general',
            '--pretrained',PRETRAINED,*common)
        run('general_plot','plot_metrics.py','runs/general/epoch_metrics.jsonl','--out','runs/general/curves.png')
        run('specialization','asr_hw.py','specialize','--data','data/general','--out','data/expert',
            '--expert',cfg['expert'],'--max-duration',str(cfg['short_max_duration']),
            '--max-words',str(cfg['short_max_words']))
        run('expert_train','train.py','--data','data/expert','--out','runs/expert',
            '--init','runs/general/general.nemo',*common)
        run('expert_plot','plot_metrics.py','runs/expert/epoch_metrics.jsonl','--out','runs/expert/curves.png')
        for model in ['general','expert']:
            for domain,data in [('all','general'),('short','expert')]:
                label=f'{model}_{domain}'
                run(label,'evaluate.py','--model',f'runs/{model}/{model}.nemo',
                    '--manifest',f'data/{data}/test.jsonl','--out',f'evaluation/{label}')
        status('all','complete')
    except Exception as e:
        previous=json.loads((ROOT/'experiment_status.json').read_text()) if (ROOT/'experiment_status.json').exists() else {}
        status(previous.get('stage','preflight'),'failed',error=str(e))
        traceback.print_exc()
        raise
