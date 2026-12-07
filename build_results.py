"""Собирает отчёт исключительно из артефактов завершенного эксперимента.

Запуск из папки проекта: python build_results.py
Требует nbformat, matplotlib, reportlab. Не запускает обучение заново.
"""
from pathlib import Path
import base64
import json
import textwrap
import html
import csv

ROOT=Path(__file__).resolve().parent

def j(path): return json.loads((ROOT/path).read_text(encoding='utf-8'))
def rows(path): return [json.loads(s) for s in (ROOT/path).read_text().splitlines() if s.strip()]


def main():
    import nbformat as nbf
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib import colors
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.lib.enums import TA_LEFT
    assert j('experiment_status.json')['state']=='complete','Эксперимент должен завершиться'
    cfg=j('config.json'); stats=j('data/general/stats.json'); tok=j('tokenizer/report.json')
    ctc=j('data/general/ctc_filter.json'); exp=j('runs/general/experiment.json')
    transfer=j('runs/general/pretrained_transfer.json')
    selection=j('data/expert/selection.json')
    results={name:j(f'evaluation/{name}/metrics.json') for name in ['general_all','general_short','expert_all','expert_short']}
    out=ROOT/'report'; out.mkdir(exist_ok=True)
    def history(label):
        records=rows(f'runs/{label}/epoch_metrics.jsonl')
        with (ROOT/f'runs/{label}/logs/version_0/metrics.csv').open() as f:
            native={int(float(r['epoch']))+1:float(r['val_wer']) for r in csv.DictReader(f) if r.get('val_wer')}
        return [dict(r,val_wer_nemo=native[r['epoch']]) for r in records]
    plots={}
    for label in ['general','expert']:
        records=history(label)
        fig,axes=plt.subplots(2,2,figsize=(8,5.8),layout='constrained')
        for ax,keys,title in zip(axes.flat,[['train_loss','val_loss'],['val_wer_nemo','val_wer'],['val_cer'],['val_sentence_accuracy']],
                                  ['CTC loss','Validation WER','Validation CER','Exact sentence accuracy']):
            for key in keys:
                pairs=[(r['epoch'],r[key]) for r in records if key in r]
                if pairs: ax.plot(*zip(*pairs),marker='o',label={'val_wer_nemo':'NeMo (selection)','val_wer':'Transcribe (extra)'}.get(key,key))
            ax.set(title=title,xlabel='Epoch')
            if title=='CTC loss': ax.set_yscale('log')
            ax.grid(alpha=.25);ax.legend(fontsize=8)
        path=out/f'{label}_learning.png';fig.savefig(path,dpi=180);plt.close(fig);plots[label]=path
    fontdir=Path(matplotlib.get_data_path())/'fonts/ttf'
    pdfmetrics.registerFont(TTFont('DejaVu',str(fontdir/'DejaVuSans.ttf')))
    pdfmetrics.registerFont(TTFont('DejaVuBold',str(fontdir/'DejaVuSans-Bold.ttf')))
    styles=getSampleStyleSheet()
    for name in ['Normal','BodyText','Title','Heading1','Heading2']:
        styles[name].fontName='DejaVuBold' if name in ['Title','Heading1','Heading2'] else 'DejaVu'
    styles['Normal'].fontSize=9;styles['Normal'].leading=13
    styles['Title'].fontSize=22;styles['Title'].leading=27
    styles['Heading1'].fontSize=16;styles['Heading1'].leading=21
    styles['Heading2'].fontSize=12;styles['Heading2'].leading=16
    story=[]; blocks=[]
    def para(text,style='Normal'):
        story.append(Paragraph(html.escape(text),styles[style]));story.append(Spacer(1,8))
        blocks.append(('markdown', ('# ' if style=='Title' else '## ' if style=='Heading1' else '### ' if style=='Heading2' else '')+text))
    def table(data,widths=None):
        formatted=[[Paragraph(html.escape(str(v)),styles['Normal']) for v in row] for row in data]
        t=Table(formatted,colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e9eff5')),
                              ('VALIGN',(0,0),(-1,-1),'TOP'),('GRID',(0,0),(-1,-1),.4,colors.HexColor('#c8d3dd')),
                              ('LEFTPADDING',(0,0),(-1,-1),7),('RIGHTPADDING',(0,0),(-1,-1),7),
                              ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.append(t);story.append(Spacer(1,12))
        md='| '+' | '.join(map(str,data[0]))+' |\n| '+' | '.join(['---']*len(data[0]))+' |\n'
        md+='\n'.join('| '+' | '.join(str(v).replace('|','/') for v in row)+' |' for row in data[1:])
        blocks.append(('markdown',md))
    def page(): story.append(PageBreak())
    def pic(path):
        story.append(Image(str(path),width=495,height=359));story.append(Spacer(1,10));blocks.append(('image',path))
    pct=lambda v:f'{100*v:.2f}%'
    para('Домашнее задание № 1','Title')
    para('Распознавание русской речи: токенизация, общая модель и эксперт по коротким фразам','Heading2')
    para('Индивидуальный идентификатор: golikovalex. Эксперимент выполнен на сервере № 2, NVIDIA Tesla V100-PCIE-32GB.')
    para('Вариант сервера 2 подтверждён пользователем: BPE, 153 токена, эксперт по коротким фразам. Числовой порог в доступных материалах сервера не найден: до обучения выбраны целые записи до 3 секунд и до 5 слов включительно.')
    para('Полученные результаты','Heading1')
    para('all - весь общий test; short - его подмножество коротких фраз. Аудио не обрезается и не зашумляется; обе модели оцениваются на одинаковых записях внутри каждого теста.')
    table([['Модель / тест','N','WER','CER','Точное предложение']]+[
        [name,v['overall']['records'],pct(v['overall']['wer']),pct(v['overall']['cer']),pct(v['overall']['sentence_accuracy'])] for name,v in results.items()], [145,40,75,75,160])
    gain=results['general_short']['overall']['wer']-results['expert_short']['overall']['wer']
    clean=results['expert_all']['overall']['wer']-results['general_all']['overall']['wer']
    para(f'Изменение WER эксперта относительно общей модели: на коротких фразах {100*(-gain):+.2f} п.п.; на всём тесте {100*clean:+.2f} п.п. Отрицательное изменение означает улучшение.')
    para('Короткий тест является частью общего, поэтому эти две оценки не независимы. Test отложен от нашего дообучения; состав предобучения исходного checkpoint неизвестен. Статистическая значимость различий не оценивалась.')
    page()
    para('1. Данные и токенизатор','Heading1')
    table([['Выборка','Записей после QC','Часов','СОВА / Golos']]+[
        [s,stats[s]['records'],f"{stats[s]['hours']:.3f}",f"{stats[s]['sources']['sova']} / {stats[s]['sources']['golos']}"] for s in ['train','val','test']], [100,135,80,180])
    para(f"QC исключил {stats['rejected']} записи: {json.dumps(stats['rejection_reasons'],ensure_ascii=False)}. Аудиоконфликты изолированы целиком, включая обе версии транскрипции.")
    para('Источники: учебная копия СОВА /share/sova/sova3_man.json; Golos train/10hours.jsonl; официальный Golos test crowd и farfield. Выборка детерминирована seed=2026. Из каждого корпуса запрошено до 2000 train, 150 val и 150 test записей.')
    para('В разметке нет ID дикторов и исходных аудиокниг. Одинаковые нормализованные тексты объединены и не пересекают split; также проверены точные аудиодубликаты. Независимость по дикторам и по исходным книгам не доказана.')
    para('Аудио приведено к mono PCM16, 16 кГц; проверены фактическая длительность, NaN/Inf, грубый клиппинг и тишина. Удалён DC, ограничен пик. Для выборки использованы записи 0,5–16 с; программный предел задания 20 с. Транскрипции не обрезались.')
    para('Текст: NFKC, нижний регистр, ё→е, пунктуация→пробелы. Цифры, латиница и шумовые теги отклонены как неоднозначные. Автоматический QC не доказывает корректность всех транскрипций; ручное прослушивание не выполнялось.')
    para(f"CTC-проверка: train {ctc['train']['before']} → {ctc['train']['after']}; val {ctc['val']['before']} → {ctc['val']['after']}. Test не фильтруется по длине токенов. Аудит сохранён в ctc_rejected.jsonl.")
    para('SentencePiece BPE обучен только на train. Размер 153 включает <unk>; CTC blank добавляет 154-й выходной класс. Полное покрытие русского алфавита после ё→е, максимальная длина подслова 12. Частые фрагменты объединяются, новые слова раскладываются на подслова.')
    table([['Проверка','Train','Validation'],['Неизвестные токены',tok['train']['unknown_tokens'],tok['val']['unknown_tokens']],
           ['Ошибки encode/decode',tok['train']['roundtrip_errors'],tok['val']['roundtrip_errors']],
           ['Токенов на слово',f"{tok['train']['tokens_per_word']:.3f}",f"{tok['val']['tokens_per_word']:.3f}"]],[255,120,120])
    compare=j('tokenizer/parameter_comparison.json')
    para(f"Проверка параметров на validation: максимальная длина подслова 4 даёт {compare['max4']['tokens_per_word']:.3f} токена/слово; длина 12 - {compare['max12']['tokens_per_word']:.3f}. В обоих случаях нет неизвестных токенов и ошибок восстановления. Оставлена длина 12; размер словаря 153 фиксирован вариантом, а не подбирался по test. Test в сравнении не использовался.")
    page()
    para('2. Архитектура и обучение','Heading1')
    para('Использован EncDecCTCModelBPE в установленном NeMo. Из учебного FastConformer-Hybrid-TDT-CTC-BPE.nemo перенесены энкодер и mel-препроцессор; TDT-декодер не используется. CTC-голова работает с собственным словарём.')
    enc=transfer['encoder']
    table([['Параметр','Значение'],['Вход','80 log-mel полос; окно 25 мс, шаг 10 мс'],
           ['Энкодер',f"{enc['n_layers']} блоков FastConformer, d_model={enc['d_model']}, heads={enc['n_heads']}"],
           ['Subsampling / свёртка',f"×{enc['subsampling_factor']}; kernel={enc['conv_kernel_size']}"],
           ['Параметры',f"Всего {exp['parameters']:,}; обучаемых {exp['trainable_parameters']:,}"],
           ['Перенос CTC-головы',f"{transfer['copied_token_rows']} совпадающих токенов + blank; остальные инициализированы заново"],
           ['Обучаемые слои','Последние 2 блока энкодера и CTC-голова; остальные слои заморожены'],
           ['Batch',f"{cfg['batch_size']} × accumulation {cfg['accumulate_grad_batches']}"],
           ['Оптимизация',f"AdamW; lr={cfg['learning_rate']} / {cfg['expert_learning_rate']}; weight decay=0.01"],
           ['Планировщик','CosineAnnealing, warmup=10%, min_lr=1e-6'],
           ['Эпохи / точность',f"Общая {cfg['epochs_general']}, эксперт {cfg['epochs_expert']}; FP32 на V100"]],[175,320])
    para('Замороженный энкодер переводится в eval, последние два блока - в train. Это сохраняет статистики BatchNorm замороженных слоёв. Используется SpecAugment. Лучший checkpoint выбирается по validation WER, а не test.')
    versions=[line for line in (ROOT/'runs/general/environment.txt').read_text().splitlines() if line.split('==')[0] in ['torch','torchaudio','nemo_toolkit','nemo-toolkit','lightning','sentencepiece','numpy']]
    para('Версии серверной среды: '+', '.join(versions)+'.')
    para('Сохраняются конфигурация, seed, версии ПО, исходные веса и метрики эпох. CUDA CTC backward недетерминирован: строгий запрет заменён предупреждением. Поэтому фиксированный seed не гарантирует побитовое повторение.')
    para('Метрики: WER=(S+D+I)/N, CER - аналогично по символам без пробелов. Ошибки суммируются по корпусу. Sentence accuracy - доля полностью совпавших предложений. WER может превышать 100%; 1-WER не используется как точность предложений.')
    page()
    para('3. Общая модель','Heading1');pic(plots['general'])
    hist=history('general');best=j('runs/general/selected_checkpoint.json')
    para(f"Выполнено эпох: {len(hist)}. Лучший validation WER: {pct(best['val_wer'])}. По первой и последней эпохам: {pct(hist[0]['val_wer_nemo'])} → {pct(hist[-1]['val_wer_nemo'])}.")
    para('На графиках показаны реальные журналы обучения; шкала loss логарифмическая. Train loss усредняется по записям; validation loss считается без train-аугментации. Их уровни не обязаны совпадать. Выбор лучшего checkpoint не обязательно соответствует последней эпохе.')
    best_loss=min(hist,key=lambda r:r['val_loss'])
    para(f"Минимальный validation CTC loss {best_loss['val_loss']:.3f} достигнут на эпохе {best_loss['epoch']}; последний loss {hist[-1]['val_loss']:.3f}. Train loss: {hist[0]['train_loss']:.3f} → {hist[-1]['train_loss']:.3f}. Рост validation loss при падении train loss указывает на возможное переобучение; checkpoint выбирается по WER.")
    para('На графике WER показаны два реально измеренных пути: NeMo validation (критерий выбора checkpoint) и дополнительный transcribe, из которого рассчитаны CER и точность предложений. Их WER немного различается; причины различия отдельно не исследовались. Все итоговые test-оценки выполнены одним и тем же transcribe-путём.')
    para('Файл общей модели: runs/general/general.nemo. Токенизатор включён в .nemo и сохранён отдельными файлами.')
    page()
    para('4. Эксперт по коротким фразам','Heading1');pic(plots['expert'])
    hist=history('expert');best=j('runs/expert/selected_checkpoint.json')
    para(f"Специализация: целые записи длительностью ≤{selection['max_duration']:g} с и числом слов ≤{selection['max_words']}. Train: {selection['train']['records']}, val: {selection['val']['records']}, test: {selection['test']['records']}. Отбор выполняется отдельно внутри исходных split; аудио и транскрипции не меняются. Пересечения по тексту, аудио и группе проверяются.")
    para(f"Эксперт стартовал с лучшей общей модели; токенизатор совпадает побайтово. Выполнено эпох: {len(hist)}. Лучший validation WER: {pct(best['val_wer'])}.")
    para(f"Validation WER по эпохам эксперта: {pct(hist[0]['val_wer_nemo'])} → {pct(hist[-1]['val_wer_nemo'])}. Выборка коротких фраз мала: отдельная ошибка заметно меняет WER, особенно у однословных и двухсловных реплик. Оценивать устойчивость нужно на большем независимом наборе.")
    best_epoch=min(hist,key=lambda r:r['val_wer_nemo'])['epoch']
    para(f"Минимальный validation WER достигнут на эпохе {best_epoch}. Падение train loss при росте validation WER указывает на переобучение на малом специализированном наборе. В итоговый файл сохранён лучший checkpoint, а не последний.")
    para('Файл эксперта: runs/expert/expert.nemo. Специализация получена отбором коротких реальных записей; это не отдельный корпус команд. Результат не доказывает улучшение на любых коротких фразах или новых дикторах.')
    page()
    para('5. Примеры и выводы','Heading1')
    predictions=rows('evaluation/expert_short/predictions.jsonl')
    selected=sorted(predictions,key=lambda r:r['wer'])
    examples=selected[:2]+selected[-2:]
    for i,r in enumerate(examples,1):
        para(f"Пример {i}. Корпус {r['source']}, WER {pct(r['wer'])}",'Heading2')
        para('Эталон: '+r['text']);para('Распознано: '+r['prediction'])
        blocks.append(('audio',r))
    para(f'На коротких фразах эксперт '+('улучшил' if gain>0 else 'не улучшил')+f' WER: изменение {100*(-gain):+.2f} п.п. На всём тесте изменение составило {100*clean:+.2f} п.п. Внутри каждого теста общая модель и эксперт сравниваются на одних и тех же записях.')
    total_errors=lambda r:sum(r[k] for k in ['substitutions','deletions','insertions'])
    ga=results['general_short']['overall'];ex=results['expert_short']['overall']
    para(f"На коротком test ({ga['reference_words']} эталонных слов) общая модель допустила {total_errors(ga)} словесных ошибок, эксперт - {total_errors(ex)}. Статистическая значимость не оценивалась; CER и точность фразы нужно рассматривать отдельно.")
    para('Ограничения: небольшой объём дообучения и короткого теста, неизвестный состав предобучения, отсутствие speaker-disjoint гарантии. Специализация и 153 токена подтверждены пользователем; числовое определение короткой фразы выбрано самостоятельно. Командная часть из пяти студентов не подтверждена.')
    para('Артефакты и воспроизведение','Heading2')
    para('run_server_experiment.py запускает smoke, обучение, отбор коротких фраз, четыре test-оценки и графики. server_dataset.py создаёт выборку из исходных корпусов; reuse_prepared.py повторно использует прошедшее QC аудио с новым токенизатором. Полные версии среды находятся в runs/general/environment.txt. Метрики и все гипотезы: evaluation/.')
    para('Источники: условие dz2026.pdf (стр. 1-4); github.com/sovaai/sova-dataset; github.com/sberdevices/golos; документация NVIDIA NeMo ASR. Учебный checkpoint: /share/asr/FastConformer-Hybrid-TDT-CTC-BPE.nemo.')
    def footer(canvas,doc):
        canvas.setFont('DejaVu',8);canvas.setFillColor(colors.HexColor('#58677a'))
        canvas.drawString(50,25,'ДЗ № 1 · распознавание речи · golikovalex')
        canvas.drawRightString(545,25,str(doc.page))
    SimpleDocTemplate(str(out/'homework1_report.pdf'),pagesize=(595.28,841.89),rightMargin=50,leftMargin=50,
                      topMargin=40,bottomMargin=45,title='ДЗ 1: распознавание речи',author='golikovalex').build(story,onFirstPage=footer,onLaterPages=footer)
    nb=nbf.v4.new_notebook();cells=[];execution=0
    for kind,value in blocks:
        if kind=='markdown': cells.append(nbf.v4.new_markdown_cell(value))
        elif kind=='image':
            execution+=1
            c=nbf.v4.new_code_cell(f"from IPython.display import display, Image\ndisplay(Image(filename={str(value.relative_to(ROOT))!r}))")
            c.execution_count=execution;c.outputs=[nbf.v4.new_output('display_data',data={'image/png':base64.b64encode(value.read_bytes()).decode(),'text/plain':'Графики из реальных метрик эпох'})];cells.append(c)
        elif kind=='audio':
            # Аудио копируется сборщиком артефактов; в отчёт встраивается только при наличии.
            p=ROOT/'samples'/Path(value['audio_filepath']).name
            if p.exists():
                execution+=1
                c=nbf.v4.new_code_cell(f"from IPython.display import display, Audio\ndisplay(Audio(filename={str(p.relative_to(ROOT))!r}))")
                from IPython.display import Audio
                c.execution_count=execution;c.outputs=[nbf.v4.new_output('display_data',data={'text/html':Audio(filename=str(p))._repr_html_(),'text/plain':'Реальный аудиопример из теста'})];cells.append(c)
    cells.append(nbf.v4.new_markdown_cell('## Исходный код\nВсе скрипты приложены рядом. Следующая ячейка показывает реализацию обучения; повторный запуск эксперимента выполняется отдельно.'))
    c=nbf.v4.new_code_cell("from pathlib import Path\nprint(Path('train.py').read_text())")
    execution+=1;c.execution_count=execution;c.outputs=[nbf.v4.new_output('stream',name='stdout',text=(ROOT/'train.py').read_text())];cells.append(c)
    nb.cells=cells;nb.metadata={'kernelspec':{'display_name':'Python 3','name':'python3','language':'python'},'language_info':{'name':'python'}}
    nbf.validate(nb);nbf.write(nb,ROOT/'homework1.ipynb')
    print('Created',out/'homework1_report.pdf','and homework1.ipynb')


if __name__=='__main__': main()
