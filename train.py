"""Обучение общей модели или эксперта в NVIDIA NeMo 3.0 (Linux/CUDA)."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from asr_hw import read_jsonl, write_json, write_jsonl, metrics


def model_config(cfg, tokenizer):
    # Компактный Conformer; это учебный выбор, а не стандартный Conformer-Small.
    return {
        'sample_rate': 16000, 'log_prediction': False, 'ctc_reduction': 'mean_batch',
        'tokenizer': {'dir': str(Path(tokenizer).resolve()), 'type': 'bpe'},
        'preprocessor': {'_target_': 'nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor',
                         'sample_rate': 16000, 'features': 80, 'n_fft': 512,
                         'window_size': .025, 'window_stride': .01, 'normalize': 'per_feature',
                         'dither': 1e-5, 'pad_to': 0},
        'encoder': {'_target_': 'nemo.collections.asr.modules.ConformerEncoder',
                    'feat_in': 80, 'n_layers': 8, 'd_model': 176, 'n_heads': 4,
                    'subsampling': 'striding', 'subsampling_factor': 4,
                    'ff_expansion_factor': 4, 'self_attention_model': 'rel_pos',
                    'conv_kernel_size': 31, 'dropout': .1, 'dropout_att': .1},
        'decoder': {'_target_': 'nemo.collections.asr.modules.ConvASRDecoder',
                    'feat_in': 176, 'num_classes': -1, 'vocabulary': []},
        'spec_augment': {'_target_': 'nemo.collections.asr.modules.SpectrogramAugmentation',
                         'freq_masks': 2, 'freq_width': 12, 'time_masks': 2, 'time_width': .05},
        'decoding': {'strategy': 'greedy_batch'},
    }


def transcribe_texts(model, rows, batch_size):
    hypotheses = model.transcribe([r['audio_filepath'] for r in rows], batch_size=batch_size,
                                 return_hypotheses=False)
    if isinstance(hypotheses, tuple):
        hypotheses = hypotheses[0]
    texts = [h if isinstance(h, str) else h.text for h in hypotheses]
    if len(texts) != len(rows):
        raise RuntimeError('Количество предсказаний не совпадает с манифестом')
    return texts


def check_ctc(rows, tokenizer, subsampling_factor=4):
    # Консервативная нижняя оценка числа шагов для hop=160 и subsampling=4.
    # Соседним одинаковым токенам нужен дополнительный CTC blank.
    for r in rows:
        tokens = tokenizer.text_to_ids(r['text'])
        required = len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))
        available_lower_bound = int(r['duration'] * 16000) // (160 * subsampling_factor)
        if required > available_lower_bound:
            raise ValueError(f'Недостаточно CTC-шагов: {r["audio_filepath"]}. '
                             'Проверьте транскрипцию; увеличьте разрешение энкодера осознанно.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', default='config.json'); p.add_argument('--data', required=True)
    p.add_argument('--tokenizer', required=True); p.add_argument('--out', required=True)
    p.add_argument('--pretrained', help='Перенести энкодер учебной гибридной .nemo модели в CTC')
    p.add_argument('--train-last-layers', type=int, default=0)
    p.add_argument('--init', help='Общая .nemo модель для дообучения эксперта')
    p.add_argument('--smoke', action='store_true', help='2 батча, без выдачи итоговой модели')
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if cfg['sample_rate'] != 16000:
        raise ValueError('Модель настроена на sample_rate=16000')
    if not cfg['vocab_size'] or not cfg['student_id']:
        raise ValueError('Сначала заполните индивидуальные параметры из таблицы')
    if a.init and not cfg['expert']:
        raise ValueError('Укажите подтвержденную специализацию эксперта')
    import torch
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback, ModelCheckpoint, EarlyStopping
    from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
    from omegaconf import OmegaConf, open_dict
    from nemo.collections.asr.models import EncDecCTCModelBPE

    if not torch.cuda.is_available():
        raise RuntimeError('Этот сценарий обучения рассчитан на Linux с NVIDIA GPU/CUDA')
    if cfg.get('gpu_memory_fraction'):
        torch.cuda.set_per_process_memory_fraction(cfg['gpu_memory_fraction'])
    pl.seed_everything(cfg['seed'], workers=True)
    out = Path(a.out).resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Для каждого эксперимента укажите новую папку --out')
    out.mkdir(parents=True, exist_ok=True)
    train = read_jsonl(Path(a.data)/'train.jsonl')
    val = read_jsonl(Path(a.data)/'val.jsonl')
    if not train or not val:
        raise ValueError('Пустая train/val выборка')
    checkpoint = ModelCheckpoint(dirpath=str(out/'checkpoints'), monitor='val_wer', mode='min',
                                 save_top_k=1, save_last=True, filename='epoch-{epoch:02d}-wer-{val_wer:.4f}')

    class FreezeBackbone(Callback):
        def on_train_batch_start(self, trainer, model, batch, batch_idx):
            if a.train_last_layers:
                model.encoder.eval()
                for layer in model.encoder.layers[-a.train_last_layers:]: layer.train()

    class EpochReport(Callback):
        def __init__(self):
            self.total = self.count = 0
            self.rows = []

        def on_train_epoch_start(self, trainer, model):
            self.total = self.count = 0

        def on_train_batch_end(self, trainer, model, outputs, batch, batch_idx):
            value = outputs.get('loss') if isinstance(outputs, dict) else outputs
            if value is not None:
                # Lightning возвращает loss / accumulate_grad_batches в outputs.
                self.total += float(value.detach()) * trainer.accumulate_grad_batches * len(batch[0])
                self.count += len(batch[0])

        def on_validation_end(self, trainer, model):
            if trainer.sanity_checking:
                return
            was_training = model.training
            try:
                eval_rows = val[:16] if a.smoke else val
                predicted = transcribe_texts(model, eval_rows, cfg['batch_size'])
            finally:
                model.train(was_training)
            row = {'epoch': trainer.current_epoch + 1,
                   'train_loss': self.total / max(1, self.count),
                   **{f'val_{k}': v for k,v in metrics([r['text'] for r in eval_rows], predicted).items()}}
            if 'val_loss' in trainer.callback_metrics:
                row['val_loss'] = float(trainer.callback_metrics['val_loss'])
            self.rows.append(row)
            write_jsonl(out/'epoch_metrics.jsonl', self.rows)

    trainer = pl.Trainer(accelerator='gpu', devices=1,
        max_epochs=1 if a.smoke else cfg['epochs_expert' if a.init else 'epochs_general'],
        precision='bf16-mixed' if torch.cuda.is_bf16_supported() else '32-true',
        accumulate_grad_batches=cfg['accumulate_grad_batches'], gradient_clip_val=1.,
        deterministic="warn", num_sanity_val_steps=0, log_every_n_steps=1,
        limit_train_batches=2 if a.smoke else 1.0, limit_val_batches=2 if a.smoke else 1.0,
        callbacks=[FreezeBackbone(), EpochReport(), checkpoint, EarlyStopping(monitor='val_wer', mode='min', patience=7)],
        logger=[CSVLogger(str(out), name='logs'), TensorBoardLogger(str(out), name='tensorboard')])
    if a.init:
        model = EncDecCTCModelBPE.restore_from(a.init, trainer=trainer, map_location='cpu')
        import sentencepiece as spm
        expected = spm.SentencePieceProcessor(model_file=str(Path(a.tokenizer)/'tokenizer.model'))
        # Проверяем саму модель токенизатора, а не только число классов.
        if model.tokenizer.tokenizer.serialized_model_proto() != expected.serialized_model_proto():
            raise ValueError('У общей модели другой токенизатор; заменять его у эксперта нельзя')
    else:
        mc = model_config(cfg, a.tokenizer)
        transfer = {}
        if a.pretrained:
            import tarfile, io
            with tarfile.open(a.pretrained) as archive:
                names=archive.getnames()
                base_cfg=OmegaConf.load(io.BytesIO(archive.extractfile(next(n for n in names if n.endswith('model_config.yaml'))).read()))
                for key in ['preprocessor','encoder']:
                    mc[key]=OmegaConf.to_container(base_cfg[key],resolve=True)
                mc['decoder']['feat_in']=mc['encoder']['d_model']
                weights=torch.load(io.BytesIO(archive.extractfile(next(n for n in names if n.endswith('model_weights.ckpt'))).read()),map_location='cpu',weights_only=False)
                import sentencepiece as spm
                old_sp=spm.SentencePieceProcessor(model_proto=archive.extractfile(next(n for n in names if n.endswith('tokenizer.model'))).read())
            model = EncDecCTCModelBPE(cfg=OmegaConf.create(mc), trainer=trainer)
            for prefix,module in [('encoder.',model.encoder),('preprocessor.',model.preprocessor)]:
                module.load_state_dict({k[len(prefix):]:v for k,v in weights.items() if k.startswith(prefix)},strict=True)
            # Сохраняем выходные веса только у дословно совпадающих токенов и blank.
            old_vocab={old_sp.id_to_piece(i):i for i in range(old_sp.get_piece_size())}
            head=model.decoder.state_dict(); copied=0
            with torch.no_grad():
                for i in range(model.tokenizer.vocab_size):
                    token=model.tokenizer.ids_to_tokens([i])[0]
                    if token not in old_vocab: continue
                    for key in head:
                        head[key][i].copy_(weights['ctc_decoder.'+key][old_vocab[token]])
                    copied+=1
                for key in head: head[key][-1].copy_(weights['ctc_decoder.'+key][-1])
            model.decoder.load_state_dict(head)
            transfer={'checkpoint':a.pretrained,'copied_token_rows':copied,'new_vocab_size':model.tokenizer.vocab_size,
                      'encoder':mc['encoder'],'test_caveat':'Pretraining data are not documented; independence applies only to this fine-tuning'}
            write_json(out/'pretrained_transfer.json',transfer)
            del weights
        else:
            model = EncDecCTCModelBPE(cfg=OmegaConf.create(mc), trainer=trainer)
    if a.train_last_layers:
        for param in model.encoder.parameters(): param.requires_grad_(False)
        for layer in model.encoder.layers[-a.train_last_layers:]:
            for param in layer.parameters(): param.requires_grad_(True)

    if model.tokenizer.vocab_size != cfg['vocab_size']:
        raise ValueError('Размер токенизатора не соответствует таблице')
    factor=int(model.cfg.encoder.subsampling_factor)
    check_ctc(train + val, model.tokenizer, factor)
    def dataset_config(split):
        return {'manifest_filepath': str((Path(a.data)/f'{split}.jsonl').resolve()),
                'sample_rate': cfg['sample_rate'], 'batch_size': cfg['batch_size'],
                'shuffle': split=='train', 'num_workers': cfg['num_workers'],
                'pin_memory': True, 'min_duration': cfg['min_duration'],
                'max_duration': cfg['max_duration'], 'use_start_end_token': False}
    model.setup_training_data(OmegaConf.create(dataset_config('train')))
    model.setup_validation_data(OmegaConf.create(dataset_config('val')))
    optim_cfg=OmegaConf.create({'name':'adamw',
        'lr':cfg['expert_learning_rate' if a.init else 'learning_rate'], 'weight_decay':.01,
        'sched':{'name':'CosineAnnealing', 'warmup_ratio':.1, 'min_lr':1e-6}})
    with open_dict(model.cfg): model.cfg.optim=optim_cfg
    model.setup_optimization(optim_cfg)
    OmegaConf.save(model.cfg, out/'model_config.yaml')
    write_json(out/'experiment.json', dict(cfg, init=a.init, smoke=a.smoke,
               parameters=sum(p.numel() for p in model.parameters()), trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad), pretrained=a.pretrained, train_last_layers=a.train_last_layers, gpu=torch.cuda.get_device_name(0)))
    (out/'environment.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'], text=True))
    trainer.fit(model)
    if a.smoke:
        print('SMOKE завершен. Это техническая проверка, итоговая .nemo не создана.')
        return
    if not checkpoint.best_model_path:
        raise RuntimeError('Нет лучшего checkpoint по validation WER')
    # Загружаем только веса в уже сконструированную модель с тем же токенизатором.
    best = torch.load(checkpoint.best_model_path, map_location='cpu', weights_only=False)
    model.load_state_dict(best['state_dict'], strict=True)
    model.save_to(str(out/('expert.nemo' if a.init else 'general.nemo')))
    write_json(out/'selected_checkpoint.json', {'path': checkpoint.best_model_path,
                                               'val_wer': float(checkpoint.best_model_score)})


if __name__ == '__main__':
    main()
