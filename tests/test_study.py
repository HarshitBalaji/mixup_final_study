import json
from pathlib import Path

import numpy as np
import pytest
import torch

from mixup_final.data import make_manifest, budget_indices
from mixup_final.model import SmallCNN, trainable_parameters
from mixup_final.mixing import mix_batch, mix_loss, derangement, local_neighbors
from mixup_final.metrics import summarize_probabilities
from mixup_final.train import RunConfig, run_dir, check_locked
from mixup_final.report import paired_rows


def test_model_shapes_and_count():
    for ch, nparams, s in [(1, 94186, 28), (3, 94762, 32)]:
        m = SmallCNN(ch)
        assert m(torch.zeros(4, ch, s, s)).shape == (4,10)
        assert trainable_parameters(m) == nparams
        assert m.embedding(torch.randn(2,ch,s,s)).shape == (2,128)


def test_fixed_split_no_overlap_nested_and_stratified():
    targets = np.repeat(np.arange(10), 100)
    manifest = make_manifest(targets)
    ids = {x:set(manifest[x]) for x in ('train_pool','validation','holdout')}
    assert len(ids['train_pool']) == 890
    assert len(ids['validation']) == 10 and len(ids['holdout']) == 100
    assert not ids['train_pool'] & ids['holdout']
    assert not ids['train_pool'] & ids['validation']
    assert not ids['holdout'] & ids['validation']
    small = set(budget_indices(targets, manifest['train_pool'], 5, 0))
    medium = set(budget_indices(targets, manifest['train_pool'], 10, 0))
    large = set(budget_indices(targets, manifest['train_pool'], 100, 0))
    assert small < medium < large
    assert all(sum(targets[list(small)] == i) == 4 for i in range(10))
    assert make_manifest(targets) == manifest


def test_mixing_targets_and_per_example_lambdas():
    x=torch.randn(12, 3, 8, 8)
    labels=torch.tensor([0,1,2,3,4,5,6,7,8,9,0,1])
    out,a,b,lam=mix_batch(x,labels,0.2,np.random.default_rng(5),
                           torch.Generator().manual_seed(10))
    assert out.shape == x.shape
    assert lam.shape == (12,)
    assert len(set(lam.tolist())) > 2  # per-example, not per-minibatch
    assert lam.min() >= 0 and lam.max() <= 1
    logits=torch.randn(12,10,requires_grad=True)
    loss=mix_loss(logits,a,b,lam)
    manual=(lam*torch.nn.functional.cross_entropy(logits,a,reduction='none')
             +(1-lam)*torch.nn.functional.cross_entropy(logits,b,reduction='none')).mean()
    assert torch.allclose(loss,manual)
    loss.backward()
    assert logits.grad is not None


def test_random_partner_is_derangement():
    order=derangement(100,torch.Generator().manual_seed(5))
    assert not torch.any(order==torch.arange(100))


def test_local_pairing_never_self():
    z=torch.randn(9,12)
    ids=local_neighbors(z,3,torch.Generator().manual_seed(5))
    assert (ids>=0).all() and (ids<9).all()
    assert not torch.any(ids==torch.arange(9))


def test_probabilities_and_ece():
    labels=np.arange(10)
    probs=np.eye(10)*0.91+0.09/10
    metrics=summarize_probabilities(probs,labels)
    assert metrics['accuracy']==100
    assert metrics['macro_f1']==100
    assert abs(metrics['brier']-(0.09**2*0.9))<1e-8
    assert metrics['ece']>0
    assert len(metrics['confusion_matrix'])==10


def test_runs_different_fractions_and_params_have_different_paths(tmp_path):
    a=RunConfig('cifar10',5,'mixup_only',0)
    b=RunConfig('cifar10',10,'mixup_only',0)
    c=RunConfig('cifar10',5,'mixup_only',0,alpha=0.4)
    assert len({str(run_dir(tmp_path,v)) for v in (a,b,c)})==3


def test_locked_protocol_rejects_mismatch(tmp_path):
    lock={'epochs':20,'alpha':{'cifar10':0.2,'fashion_mnist':0.2},
          'lr':0.01,'batch_size':128,'momentum':0.9,'weight_decay':0.0005,
          'workers':2,'neighbor_k':5,'seeds':[0,1,2,3]}
    (tmp_path/'protocol_lock.json').write_text(json.dumps(lock))
    check_locked(RunConfig('cifar10',5,'none',0,phase='final'),tmp_path)
    with pytest.raises(RuntimeError):
        check_locked(RunConfig('cifar10',5,'none',0,phase='final',epochs=30),tmp_path)


def test_paired_differences():
    import pandas as pd
    rows=[]
    for s in [0,1,2,3]:
        for cond, v in [('none',50+s),('mixup_only',51+s),('ordinary',48+s),('mixup_ordinary',49+s)]:
            rows.append({'dataset':'cifar10','fraction':5,'seed':s,'condition':cond,'val_accuracy':v})
    out=paired_rows(pd.DataFrame(rows))
    d={r['comparison']:r['mean_diff_pp'] for r in out}
    assert d['mixup_only - none']==1.0
    assert d['mixup_ordinary - ordinary']==1.0
