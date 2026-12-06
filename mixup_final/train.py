"""Independent training runs, resumable checkpoints, validation-only reporting."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
import hashlib
import json
import os
import random
import shutil
import time
import csv

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from .data import get_datasets, DATASETS, FRACTIONS
from .model import SmallCNN, trainable_parameters
from .mixing import mix_batch, mix_loss
from .metrics import evaluate

CONDITIONS = ('none', 'ordinary', 'mixup_only', 'mixup_ordinary', 'local_mixup')


@dataclass(frozen=True)
class RunConfig:
    dataset: str
    fraction: int
    condition: str
    seed: int
    epochs: int = 20
    alpha: float = 0.2
    lr: float = 0.01
    batch_size: int = 128
    momentum: float = 0.9
    weight_decay: float = 0.0005
    workers: int = 2
    phase: str = 'calibration'
    neighbor_k: int = 5
    amp: bool = False

    def validate(self):
        if self.dataset not in DATASETS or self.fraction not in FRACTIONS:
            raise ValueError('Unknown dataset or label fraction')
        if self.condition not in CONDITIONS or self.phase not in ('calibration', 'final', 'variant'):
            raise ValueError('Unknown condition or phase')
        if self.condition == 'local_mixup' and self.phase != 'variant':
            raise ValueError('local_mixup only runs in the variant phase')
        if self.seed < 0 or self.epochs not in (20, 30) or self.batch_size < 1 or self.alpha <= 0:
            raise ValueError('Invalid seed/epochs/batch-size/alpha')
        if self.lr <= 0 or self.workers < 0 or self.neighbor_k < 1:
            raise ValueError('Invalid learning rate/workers/k')


def run_dir(workspace: Path, cfg: RunConfig):
    cfg.validate()
    contents = json.dumps(asdict(cfg), sort_keys=True)
    digest = hashlib.sha256(contents.encode()).hexdigest()[:12]
    return (workspace / 'runs' / cfg.phase / cfg.dataset / f'{cfg.fraction}pct' /
            cfg.condition / f'seed{cfg.seed:02d}_ep{cfg.epochs}_a{cfg.alpha:g}_{digest}')


def locked_config(workspace: Path):
    path = workspace / 'protocol_lock.json'
    if not path.exists():
        raise RuntimeError('Protocol not locked. Run: python -m mixup_final.cli lock --help')
    return json.loads(path.read_text())


def check_locked(cfg: RunConfig, workspace: Path):
    lock = locked_config(workspace)
    if cfg.epochs != lock['epochs'] or cfg.alpha != lock['alpha'][cfg.dataset]:
        raise RuntimeError('Epochs or alpha differ from locked final study configuration')
    for key in ('lr', 'batch_size', 'momentum', 'weight_decay', 'workers'):
        if getattr(cfg, key) != lock[key]:
            raise RuntimeError(f'{key} differs from locked protocol')
    if cfg.neighbor_k != lock['neighbor_k']:
        raise RuntimeError('Locality k differs from locked protocol')
    if cfg.seed not in lock['seeds']:
        raise RuntimeError('Seed differs from locked protocol')
    if cfg.phase == 'variant' and (cfg.condition != 'local_mixup' or cfg.fraction not in (5, 10)):
        raise RuntimeError('Locality variant restricted to 5% and 10%')
    return lock


def seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def choose_device(label: str):
    device = torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if label == 'auto' else label)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but not available')
    return device


def loader(ds, cfg, device, *, epoch=None, shuffle=False):
    # Independent, reproducible per-epoch worker RNGs and sample permutations.
    g = torch.Generator(device='cpu').manual_seed(
        641221 + 71993 * cfg.seed + (epoch or 0))
    return DataLoader(ds, batch_size=cfg.batch_size, num_workers=cfg.workers,
                      shuffle=shuffle, generator=g, pin_memory=(device.type=='cuda'))


def write_csv(path: Path, records):
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    os.replace(tmp, path)


def save_torch(path: Path, payload):
    tmp = path.with_suffix('.tmp')
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_weights(path: Path, device):
    return torch.load(path, map_location=device, weights_only=False)


def config_hash(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as fp:
        for blob in iter(lambda: fp.read(1048576), b''):
            h.update(blob)
    return h.hexdigest()


def train_one(cfg: RunConfig, workspace: Path, data_root: Path, *, device_name='auto',
              download=True, force=False):
    cfg.validate()
    if cfg.phase in ('final', 'variant'):
        check_locked(cfg, workspace)
    path = run_dir(workspace, cfg)
    serialized = asdict(cfg)
    config_path = path / 'config.json'
    if path.exists() and force:
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
    if config_path.exists() and json.loads(config_path.read_text()) != serialized:
        raise RuntimeError(f'Saved run config mismatch at {path}')
    config_path.write_text(json.dumps(serialized, indent=2) + '\n')
    summary_path = path / 'summary.json'
    if summary_path.exists():
        print(f'SKIP completed {path}', flush=True)
        return json.loads(summary_path.read_text())

    seed_all(cfg.seed)
    device = choose_device(device_name)
    augmented = cfg.condition in ('ordinary', 'mixup_ordinary')
    ds = get_datasets(cfg.dataset, cfg.fraction, cfg.seed, augmented, workspace, data_root, download)
    split_file = path / 'train_indices.json'
    if split_file.exists() and json.loads(split_file.read_text()) != ds['train_indices']:
        raise RuntimeError('Training subset changed; refuse resume')
    split_file.write_text(json.dumps(ds['train_indices']))
    model = SmallCNN(3 if cfg.dataset == 'cifar10' else 1).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr,
                                momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=cfg.amp and device.type=='cuda')
    feature_model = None
    feature_hash = None
    if cfg.condition == 'local_mixup':
        lock = locked_config(workspace)
        clean_cfg = RunConfig(dataset=cfg.dataset, fraction=cfg.fraction, condition='none',
                              seed=cfg.seed, epochs=lock['epochs'], alpha=lock['alpha'][cfg.dataset],
                              lr=lock['lr'], batch_size=lock['batch_size'],
                              momentum=lock['momentum'], weight_decay=lock['weight_decay'],
                              workers=cfg.workers, phase='final')
        feature_ckpt = run_dir(workspace, clean_cfg) / 'best.pt'
        if not feature_ckpt.exists():
            raise RuntimeError(f'Train the matching clean baseline first: {feature_ckpt}')
        feature_hash = config_hash(feature_ckpt)
        pinned = path / 'clean_feature_sha256.txt'
        if pinned.exists() and pinned.read_text() != feature_hash:
            raise RuntimeError('Clean reference model changed; refuse resume')
        pinned.write_text(feature_hash)
        feature_model = SmallCNN(3 if cfg.dataset == 'cifar10' else 1).to(device)
        feature_model.load_state_dict(load_weights(feature_ckpt, device)['model'])
        feature_model.eval().requires_grad_(False)

    val_loader = loader(ds['validation'], cfg, device)
    diag_count = min(len(ds['train_clean']), 1024)
    diag_ids = np.random.default_rng(29171 + cfg.seed).choice(
        len(ds['train_clean']), size=diag_count, replace=False).tolist()
    diag_loader = loader(Subset(ds['train_clean'], diag_ids), cfg, device)
    history, best_epoch, best_f1, start, elapsed = [], 0, -float('inf'), 0, 0.0
    last, best = path / 'last.pt', path / 'best.pt'
    if last.exists():
        ckpt = load_weights(last, device)
        if ckpt['config'] != serialized or ckpt.get('feature_hash') != feature_hash:
            raise RuntimeError('Saved checkpoint is incompatible')
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        scaler.load_state_dict(ckpt['scaler'])
        history, best_epoch, best_f1 = ckpt['history'], ckpt['best_epoch'], ckpt['best_f1']
        start, elapsed = ckpt['epoch'] + 1, ckpt['elapsed_seconds']
        print(f'RESUME epoch {start + 1}/{cfg.epochs}: {path}', flush=True)

    train_start = time.perf_counter()
    for epoch in range(start, cfg.epochs):
        tick = time.perf_counter()
        model.train()
        train_loader = loader(ds['train'], cfg, device, epoch=epoch, shuffle=True)
        np_rng = np.random.default_rng(53301 + 19367 * cfg.seed + epoch)
        torch_rng = torch.Generator(device='cpu').manual_seed(1337 + 81721 * cfg.seed + epoch)
        total_loss, seen = 0.0, 0
        mixed_same_class, mixed_seen = 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if cfg.condition in ('mixup_only', 'mixup_ordinary', 'local_mixup'):
                x, a, b, lam = mix_batch(x, y, cfg.alpha, np_rng, torch_rng,
                                         method=('local' if cfg.condition=='local_mixup' else 'random'),
                                         feature_model=feature_model, k=cfg.neighbor_k)
                mixed_same_class += int((a == b).sum().item())
                mixed_seen += len(y)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=cfg.amp and device.type=='cuda'):
                logits = model(x)
                loss = (mix_loss(logits, a, b, lam) if cfg.condition in
                        ('mixup_only', 'mixup_ordinary', 'local_mixup') else F.cross_entropy(logits, y))
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.detach().item()) * len(y)
            seen += len(y)
        scheduler.step()
        val = evaluate(model, val_loader, device)
        diag = evaluate(model, diag_loader, device)
        epoch_seconds = time.perf_counter() - tick
        rec = {'epoch': epoch+1, 'train_mixed_loss': total_loss / max(1, seen),
               'mix_same_class_rate': mixed_same_class / mixed_seen if mixed_seen else None,
               'train_clean_accuracy': diag['accuracy'], 'train_clean_nll': diag['nll'],
               'val_accuracy': val['accuracy'], 'val_macro_f1': val['macro_f1'],
               'val_nll': val['nll'], 'val_brier': val['brier'], 'val_ece': val['ece'],
               'val_mean_confidence': val['mean_confidence'], 'epoch_seconds': epoch_seconds}
        history.append(rec)
        if val['macro_f1'] > best_f1:
            best_f1 = val['macro_f1']
            best_epoch = epoch + 1
            save_torch(best, {'model': model.state_dict(), 'epoch': best_epoch,
                              'val': val, 'config': serialized})
        save_torch(last, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                          'scheduler': scheduler.state_dict(), 'scaler': scaler.state_dict(),
                          'history': history, 'best_epoch': best_epoch, 'best_f1': best_f1,
                          'epoch': epoch, 'elapsed_seconds': elapsed + time.perf_counter() - train_start,
                          'config': serialized, 'feature_hash': feature_hash})
        write_csv(path / 'epochs.csv', history)
        print(f'{cfg.phase} {cfg.dataset} {cfg.fraction}% {cfg.condition} seed={cfg.seed} '
              f'epoch={epoch+1}/{cfg.epochs} val_acc={val["accuracy"]:.2f}% '
              f'val_f1={val["macro_f1"]:.2f}% {epoch_seconds:.1f}s', flush=True)

    if not best.exists():
        raise RuntimeError(f'No selected checkpoint: {best}')
    best_val = load_weights(best, device)['val']
    summary = {'config': serialized, 'param_count': trainable_parameters(model),
               'train_count': len(ds['train']), 'validation_count': len(ds['validation']),
               'holdout_count': len(ds['holdout']), 'best_epoch': best_epoch,
               'val_accuracy': best_val['accuracy'], 'val_macro_f1': best_val['macro_f1'],
               'val_nll': best_val['nll'], 'val_brier': best_val['brier'],
               'val_ece': best_val['ece'], 'val_mean_confidence': best_val['mean_confidence'],
               'elapsed_seconds': elapsed + time.perf_counter() - train_start,
               'device': str(device), 'torch_version': torch.__version__,
               'feature_hash': feature_hash}
    summary_path.write_text(json.dumps(summary, indent=2) + '\n')
    print(f'DONE: {path}', flush=True)
    return summary


def holdout_one(cfg: RunConfig, workspace: Path, data_root: Path, device_name='auto', download=True):
    if cfg.phase not in ('final', 'variant'):
        raise RuntimeError('Holdout is only available for final and variant phases')
    check_locked(cfg, workspace)
    path = run_dir(workspace, cfg)
    if not (path / 'summary.json').exists():
        raise RuntimeError(f'Missing completed run: {path}')
    device = choose_device(device_name)
    ds = get_datasets(cfg.dataset, cfg.fraction, cfg.seed, False, workspace, data_root, download)
    model = SmallCNN(3 if cfg.dataset == 'cifar10' else 1).to(device)
    ckpt = load_weights(path / 'best.pt', device)
    if ckpt['config'] != asdict(cfg):
        raise RuntimeError('Checkpoint does not match locked config')
    model.load_state_dict(ckpt['model'])
    detail_path = path / 'holdout_details.json'
    if detail_path.exists():
        result = json.loads(detail_path.read_text())
    else:
        result = evaluate(model, loader(ds['holdout'], cfg, device), device)
        tmp = detail_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, indent=2)+'\n')
        os.replace(tmp, detail_path)
    scalar_metrics = {k:v for k,v in result.items() if k not in ('confusion_matrix','reliability_bins')}
    return {**asdict(cfg), **scalar_metrics, 'best_epoch': ckpt['epoch']}
