"""Independent per-example mixing coefficients and weighted cross-entropy."""
import numpy as np
import torch
import torch.nn.functional as F


def derangement(n: int, generator: torch.Generator):
    if n <= 1:
        return torch.arange(n)
    for _ in range(20):
        ix = torch.randperm(n, generator=generator)
        if not torch.any(ix == torch.arange(n)):
            return ix
    return torch.roll(torch.arange(n), shifts=1)


def local_neighbors(embeddings: torch.Tensor, k: int, generator: torch.Generator):
    """Choose one of k nearest OTHER examples in current batch (experimental proxy)."""
    n = len(embeddings)
    if n <= 1:
        return torch.arange(n)
    x = F.normalize(embeddings.float(), dim=1)
    d = torch.cdist(x, x)
    d.fill_diagonal_(float('inf'))
    nn_ids = d.topk(k=min(k, n - 1), dim=1, largest=False).indices.cpu()
    choices = torch.randint(nn_ids.shape[1], (n,), generator=generator)
    return nn_ids[torch.arange(n), choices]


def mix_batch(x, labels, alpha: float, np_rng: np.random.Generator,
              torch_rng: torch.Generator, *, method='random',
              feature_model=None, k=5):
    if alpha <= 0:
        raise ValueError('alpha must be > 0')
    n = len(labels)
    if method == 'random':
        partners = derangement(n, torch_rng)
    elif method == 'local':
        if feature_model is None:
            raise ValueError('local mixing requires a frozen clean-model feature extractor')
        with torch.no_grad():
            embeddings = feature_model.embedding(x)
        partners = local_neighbors(embeddings, k, torch_rng)
    else:
        raise ValueError(method)
    partners = partners.to(x.device)
    lam = torch.from_numpy(np_rng.beta(alpha, alpha, size=n).astype('float32')).to(x.device)
    xmix = lam[:, None, None, None] * x + (1 - lam[:, None, None, None]) * x[partners]
    return xmix, labels, labels[partners], lam


def mix_loss(logits, a, b, lam):
    pa = F.cross_entropy(logits, a, reduction='none')
    pb = F.cross_entropy(logits, b, reduction='none')
    return (lam * pa + (1 - lam) * pb).mean()
