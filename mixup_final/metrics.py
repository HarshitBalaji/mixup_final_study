"""Top-1 accuracy, macro-F1, proper scoring rules and 15-bin ECE."""
import numpy as np
import torch
import torch.nn.functional as F


def summarize_probabilities(probabilities, labels, bins=15):
    p = np.asarray(probabilities, dtype='float64')
    y = np.asarray(labels, dtype=np.int64)
    if p.ndim != 2 or p.shape[1] != 10 or len(y) != len(p) or not len(y):
        raise ValueError('Expected nonempty [N,10] probabilities and [N] labels')
    if not np.allclose(p.sum(axis=1), 1, atol=1e-4):
        raise ValueError('Probabilities must sum to 1')
    predictions = p.argmax(axis=1)
    confidence = p.max(axis=1)
    correct = predictions == y
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (y, predictions), 1)
    f1s = []
    for cls in range(10):
        tp = confusion[cls, cls]
        f1s.append(2 * tp / max(1, confusion[cls, :].sum() + confusion[:, cls].sum()))
    brier = np.sum((p - np.eye(10)[y]) ** 2, axis=1).mean()
    nll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean()
    entropy = -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis=1).mean()
    ece = 0.0
    bin_data = []
    for i in range(bins):
        lo, hi = i / bins, (i + 1) / bins
        mask = (confidence >= lo) & (confidence <= hi if i == bins-1 else confidence < hi)
        if mask.any():
            c = float(confidence[mask].mean()); a = float(correct[mask].mean())
            ece += mask.mean() * abs(a - c)
            bin_data.append({'lower':float(lo),'upper':float(hi),'n':int(mask.sum()),
                             'mean_confidence':c,'accuracy':a})
        else:
            bin_data.append({'lower':float(lo),'upper':float(hi),'n':0,
                             'mean_confidence':None,'accuracy':None})
    return {'accuracy': 100.0 * correct.mean(), 'macro_f1': 100.0 * np.mean(f1s),
            'nll': float(nll), 'brier': float(brier), 'ece': float(ece),
            'mean_confidence': float(confidence.mean()), 'entropy': float(entropy),
            'confusion_matrix': confusion.tolist(), 'reliability_bins': bin_data,
            'n': int(len(y))}


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    probs, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        p = F.softmax(model(x), dim=1).cpu().numpy()
        probs.append(p)
        labels.append(y.numpy())
    return summarize_probabilities(np.concatenate(probs), np.concatenate(labels))
