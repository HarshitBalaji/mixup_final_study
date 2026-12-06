"""Fresh, fixed stratified holdout and validation; nested training budgets."""
from pathlib import Path
import hashlib
import json
import os
import numpy as np
from torch.utils.data import Subset
from torchvision import datasets, transforms

DATASETS = ('cifar10', 'fashion_mnist')
FRACTIONS = (5, 10, 25, 50, 100)
SPLIT_SEED = 27042


def targets_of(ds):
    return np.asarray(ds.targets, dtype=np.int64)


def make_manifest(targets, seed=SPLIT_SEED):
    """10% new holdout and only 1% fixed validation, leaving 89% training pool.

    This keeps the validation-label count smaller than the 5% training budget.
    """
    y = np.asarray(targets, dtype=np.int64)
    if set(y.tolist()) != set(range(10)):
        raise ValueError('Expected ten classes numbered 0 through 9')
    result = {'version': 2, 'split_seed': seed, 'total': int(len(y)),
              'labels_sha256': hashlib.sha256(y.tobytes()).hexdigest(),
              'holdout': [], 'validation': [], 'train_pool': []}
    for cls in range(10):
        ids = np.flatnonzero(y == cls)
        rng = np.random.default_rng(seed + cls * 1009)
        ids = rng.permutation(ids)
        n = len(ids)
        h, v = round(n * .10), round(n * .01)
        result['holdout'].extend(ids[:h].tolist())
        result['validation'].extend(ids[h:h+v].tolist())
        result['train_pool'].extend(ids[h+v:].tolist())
    for k in ('holdout', 'validation', 'train_pool'):
        result[k].sort()
    return result


def load_manifest(ds, name: str, workdir: Path):
    path = workdir / 'splits' / f'{name}_manifest.json'
    expected = make_manifest(targets_of(ds))
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        got = json.loads(path.read_text(encoding='utf-8'))
        if got != expected:
            raise RuntimeError(f'Saved split manifest differs from current dataset: {path}')
        return got
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(expected, indent=2) + '\n', encoding='utf-8')
    os.replace(temp, path)
    return expected


def budget_indices(targets, pool, fraction: int, seed: int):
    """Class-stratified and nested by fraction for each seed."""
    if fraction not in FRACTIONS:
        raise ValueError(f'Unsupported fraction: {fraction}')
    y = np.asarray(targets)
    pool = np.asarray(pool, dtype=np.int64)
    selected = []
    for cls in range(10):
        cls_pool = pool[y[pool] == cls]
        rng = np.random.default_rng(39811 + 101 * seed + cls * 3907)
        ordered = rng.permutation(cls_pool)
        n = round(len(ordered) * fraction / 100)
        selected.extend(ordered[:n].tolist())
    return sorted(selected)


def transforms_for(dataset: str, augmented: bool):
    if dataset == 'cifar10':
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
        # No black zero-padding borders: reflect before crop.
        extra = [transforms.Pad(4, padding_mode='reflect'),
                 transforms.RandomCrop(32),
                 transforms.RandomHorizontalFlip()] if augmented else []
    elif dataset == 'fashion_mnist':
        mean, std = (0.2860,), (0.3530,)
        # Deliberately restrained; no horizontal flips.
        extra = [transforms.RandomAffine(degrees=0, translate=(2/28, 2/28), fill=0)] if augmented else []
    else:
        raise ValueError(dataset)
    return transforms.Compose(extra + [transforms.ToTensor(), transforms.Normalize(mean, std)])


def get_datasets(dataset: str, fraction: int, seed: int, augmented: bool,
                 workdir: Path, data_root: Path, download=True):
    if dataset not in DATASETS:
        raise ValueError(dataset)
    factory = datasets.CIFAR10 if dataset == 'cifar10' else datasets.FashionMNIST
    kw = {'root': str(data_root), 'train': True, 'download': download}
    clean_ds = factory(transform=transforms_for(dataset, False), **kw)
    manifest = load_manifest(clean_ds, dataset, workdir)
    train_ids = budget_indices(targets_of(clean_ds), manifest['train_pool'], fraction, seed)
    train_ds = (factory(transform=transforms_for(dataset, augmented), **kw)
                if augmented else clean_ds)
    return {
        'train': Subset(train_ds, train_ids),
        'train_clean': Subset(clean_ds, train_ids),
        'validation': Subset(clean_ds, manifest['validation']),
        'holdout': Subset(clean_ds, manifest['holdout']),
        'train_indices': train_ids,
        'manifest': manifest,
    }
