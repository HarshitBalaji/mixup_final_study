"""Exploratory proxy, not a mathematical proof of manifold intrusion.

Uses the clean CNN encoder trained solely on training-pool images.
A mixed image is flagged only when (i) its nearest feature-space clean
neighbour belongs to a third class and (ii) that neighbour is closer
than the median clean-to-clean nearest-neighbour distance.
"""
from pathlib import Path
import csv
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from .train import RunConfig, run_dir, locked_config, choose_device, load_weights
from .data import get_datasets
from .model import SmallCNN
from .mixing import derangement


@torch.inference_mode()
def embeddings(model, data, device, batch_size=256):
    loader = DataLoader(data, batch_size=batch_size, num_workers=0)
    feats, labs = [], []
    for x, y in loader:
        v = model.embedding(x.to(device)).cpu()
        feats.append(torch.nn.functional.normalize(v, dim=1))
        labs.extend(y.numpy().tolist())
    return torch.cat(feats), np.array(labs)


def intrusion_proxy(workspace: Path, dataset: str, fraction: int, seed: int,
                    data_root: Path, *, n=500, alpha=None, device_name='auto', download=True,
                    workers=2):
    lock = locked_config(workspace)
    if fraction not in (5, 10):
        raise ValueError('Intrusion diagnostic limited to 5% and 10%')
    alpha = lock['alpha'][dataset] if alpha is None else alpha
    cfg = RunConfig(dataset, fraction, 'none', seed, epochs=lock['epochs'],
                    alpha=lock['alpha'][dataset], lr=lock['lr'], batch_size=lock['batch_size'],
                    momentum=lock['momentum'], weight_decay=lock['weight_decay'],
                    workers=workers, neighbor_k=lock['neighbor_k'], phase='final')
    ckpt = run_dir(workspace, cfg) / 'best.pt'
    if not ckpt.exists():
        raise RuntimeError('Train clean baseline first; no checkpoint found')
    device = choose_device(device_name)
    model = SmallCNN(3 if dataset=='cifar10' else 1).to(device).eval()
    model.load_state_dict(load_weights(ckpt, device)['model'])
    ds = get_datasets(dataset, fraction, seed, False, workspace, data_root, download)
    train_set = ds['train_clean']
    feats, labels = embeddings(model, train_set, device)
    count = len(feats)
    # Reference clean-to-clean NN distance distribution, excluding self.
    # Bound reference computation to a max of 3000 examples.
    rng = np.random.default_rng(982 + seed)
    ref_ids = np.arange(count) if count<=3000 else rng.choice(count, 3000, replace=False)
    ref_feat = feats[ref_ids]
    clean_dist = torch.cdist(ref_feat.float(), ref_feat.float())
    clean_dist.fill_diagonal_(float('inf'))
    typical_distance = float(clean_dist.min(dim=1).values.median())
    n = min(n, count)
    anchors = rng.choice(count, n, replace=False)
    partners = rng.choice(count-1, n, replace=True)
    partners += (partners >= anchors).astype(np.int64)
    lambdas = rng.beta(alpha, alpha, n).astype('float32')
    mixed_features = []
    for start in range(0, n, 128):
        xs, ys = [], []
        for ai, bi, lam in zip(anchors[start:start+128], partners[start:start+128], lambdas[start:start+128]):
            x1, _ = train_set[int(ai)]
            x2, _ = train_set[int(bi)]
            xs.append(lam*x1 + (1-lam)*x2)
        batch = torch.stack(xs).to(device)
        with torch.inference_mode():
            output = torch.nn.functional.normalize(model.embedding(batch), dim=1).cpu()
        mixed_features.append(output)
    mixed_features = torch.cat(mixed_features)
    # nearest neighbour among clean training features, excluding both source images
    near_class, nearest_distance = [], []
    for start in range(0, n, 128):
        d = torch.cdist(mixed_features[start:start+128].float(), feats.float())
        for j, (a,b) in enumerate(zip(anchors[start:start+128], partners[start:start+128])):
            d[j, int(a)] = float('inf')
            d[j, int(b)] = float('inf')
        vals, idx = d.min(dim=1)
        nearest_distance.extend(vals.tolist())
        near_class.extend(labels[idx.numpy()].tolist())
    arr_classes = np.asarray(near_class)
    d = np.asarray(nearest_distance)
    third = (arr_classes != labels[anchors]) & (arr_classes != labels[partners])
    close = d <= typical_distance
    flagged = third & close
    rows = []
    for i in range(n):
        rows.append({'anchor_class':int(labels[anchors[i]]),
                     'partner_class':int(labels[partners[i]]),
                     'lambda':float(lambdas[i]), 'nearest_clean_class':int(arr_classes[i]),
                     'nearest_distance':float(d[i]), 'third_class':bool(third[i]),
                     'close_to_clean':bool(close[i]), 'proxy_flag':bool(flagged[i])})
    folder = workspace / 'reports' / 'intrusion' / dataset / f'{fraction}pct' / f'seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    if rows:
        with (folder / 'examples.csv').open('w', newline='') as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result = {'dataset':dataset, 'fraction':fraction, 'seed':seed, 'n':n,
              'alpha':alpha, 'median_clean_nn_distance':typical_distance,
              'third_class_rate':float(third.mean()),
              'intrusion_proxy_rate':float(flagged.mean()),
              'warning':'This is an exploratory feature-space proxy, not proof of manifold intrusion.'}
    (folder / 'summary.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result
