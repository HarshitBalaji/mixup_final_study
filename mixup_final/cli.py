"""Run all research phases manually; holdout evaluation is separately gated."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from dataclasses import asdict
import time
import pandas as pd

from .data import DATASETS, FRACTIONS
from .train import (RunConfig, CONDITIONS, run_dir, train_one, holdout_one,
                    locked_config, check_locked, write_csv)
from .report import configs_for_stage, stage_report, final_aggregate, compare_local_validation
from .intrusion import intrusion_proxy
from .plots import make_plots


def pbase(parser):
    parser.add_argument('--workspace', type=Path, default=Path('workspace'))
    parser.add_argument('--data-root', type=Path, default=Path('workspace/data'))
    parser.add_argument('--device', default='auto', help='auto, cpu or cuda')
    parser.add_argument('--offline', action='store_true', help='Do not download datasets')


def common(parser):
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--fraction', type=int, choices=FRACTIONS, required=True)
    parser.add_argument('--workers', type=int, default=2)


def dry_and_limit(parser):
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--max-runs', type=int, default=None,
                        help='Execute at most this many NEW configurations this invocation')
    parser.add_argument('--force', action='store_true', help='Reset ONLY this run (or stage entries)')


def command_args():
    p = argparse.ArgumentParser(description='Fresh, staged low-label Mixup study')
    sub = p.add_subparsers(dest='cmd', required=True)
    cal = sub.add_parser('calibrate', help='Stage 0: run dataset 10%% label calibration, 12 configurations')
    pbase(cal)
    cal.add_argument('--dataset', required=True, choices=DATASETS)
    cal.add_argument('--epochs', required=True, type=int, choices=(20,30))
    cal.add_argument('--workers', type=int, default=2)
    dry_and_limit(cal)

    tr = sub.add_parser('train', help='Run one custom calibration configuration')
    pbase(tr); common(tr)
    tr.add_argument('--condition', choices=CONDITIONS[:-1], required=True)
    tr.add_argument('--seed', type=int, default=90)
    tr.add_argument('--epochs', type=int, choices=(20,30), default=20)
    tr.add_argument('--alpha', type=float, default=0.2)
    tr.add_argument('--lr', type=float, default=0.01)
    tr.add_argument('--batch-size', type=int, default=128)
    tr.add_argument('--force', action='store_true')

    lk = sub.add_parser('lock', help='Lock hyperparameters BEFORE final training or holdout')
    lk.add_argument('--workspace', type=Path, default=Path('workspace'))
    lk.add_argument('--epochs', type=int, required=True, choices=(20,30))
    lk.add_argument('--alpha-cifar10', type=float, required=True)
    lk.add_argument('--alpha-fashion-mnist', type=float, required=True)
    lk.add_argument('--lr', type=float, default=0.01)
    lk.add_argument('--batch-size', type=int, default=128)
    lk.add_argument('--workers', type=int, default=2)
    lk.add_argument('--neighbor-k', type=int, default=5)
    lk.add_argument('--skip-local', action='store_true', help='Exclude targeted local mixing stage from holdout')
    lk.add_argument('--confirm-validation-only', action='store_true', required=True,
                    help='Affirm hyperparameters chosen without using the new holdout')

    stage = sub.add_parser('stage', help='Stage 1–10: 4 conditions x 4 seeds')
    pbase(stage); common(stage); dry_and_limit(stage)
    local = sub.add_parser('local-stage', help='Stage 11: local Mixup, 5%% and 10%%')
    pbase(local); common(local); dry_and_limit(local)
    repo = sub.add_parser('report', help='Recreate a stage validation-only report')
    repo.add_argument('--workspace', type=Path, default=Path('workspace'))
    repo.add_argument('--dataset', choices=DATASETS, required=True)
    repo.add_argument('--fraction', type=int, choices=FRACTIONS, required=True)
    repo.add_argument('--phase', choices=('final','variant'), default='final')

    cr = sub.add_parser('calibration-report', help='Summarize all calibration summaries')
    cr.add_argument('--workspace', type=Path, default=Path('workspace'))
    cr.add_argument('--dataset', choices=DATASETS)

    dn = sub.add_parser('intrusion', help='Quantify exploratory feature-space conflict proxy')
    pbase(dn); common(dn)
    dn.add_argument('--seed', type=int, default=0)
    dn.add_argument('--alpha', type=float)
    dn.add_argument('--n', type=int, default=500)

    holdout = sub.add_parser('holdout', help='One-time heldout evaluation after ALL selected runs completed')
    pbase(holdout)
    holdout.add_argument('--dry-run', action='store_true')
    holdout.add_argument('--confirm-final', action='store_true',
                         help='Allow ONE evaluation on reserved holdout')

    analysis = sub.add_parser('analyze', help='Aggregate per-run validation or locked holdout metrics')
    analysis.add_argument('--workspace', type=Path, default=Path('workspace'))
    analysis.add_argument('--split', choices=('validation','holdout'), default='validation')
    analysis.add_argument('--phase', choices=('final','variant'), default='final')
    localcmp = sub.add_parser('compare-local', help='Pair local with random Mixup validation results')
    localcmp.add_argument('--workspace', type=Path, default=Path('workspace'))
    graph = sub.add_parser('plots', help='Plot aggregated accuracy and matched differences')
    graph.add_argument('--workspace', type=Path, default=Path('workspace'))
    graph.add_argument('--split', choices=('validation','holdout'), default='validation')
    graph.add_argument('--phase', choices=('final','variant'), default='final')

    return p.parse_args()


def report_calibration(workspace, dataset=None):
    rows = []
    for path in (workspace/'runs'/'calibration').rglob('summary.json'):
        obj = json.loads(path.read_text())
        cfg = obj['config']
        if dataset and cfg['dataset'] != dataset:
            continue
        rows.append({**cfg, 'val_accuracy':obj['val_accuracy'],
                     'val_macro_f1':obj['val_macro_f1'], 'val_nll':obj['val_nll'],
                     'val_ece':obj['val_ece'], 'best_epoch':obj['best_epoch'],
                     'elapsed_seconds':obj['elapsed_seconds']})
    if not rows:
        print('No calibration runs found')
        return
    folder = workspace/'reports'/'calibration'
    folder.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows).sort_values(['dataset','epochs','condition','alpha','seed'])
    df.to_csv(folder/'per_run.csv', index=False)
    keys = ['dataset','fraction','epochs','condition','alpha','lr']
    agg = df.groupby(keys, as_index=False).agg(runs=('seed','count'),
                  val_f1_mean=('val_macro_f1','mean'),
                  val_acc_mean=('val_accuracy','mean'),
                  val_nll_mean=('val_nll','mean'),
                  best_epoch_mean=('best_epoch','mean'),
                  time_mean_s=('elapsed_seconds','mean'))
    agg.to_csv(folder/'summary.csv', index=False)
    print(agg.to_string(index=False, float_format=lambda x:f'{x:.3f}'))
    print('Saved:', folder)


def list_calibration(a):
    # 12 runs per dataset/epoch: two seeds x [None, Ordinary,
    # Mixup-only α 0.05/0.2/0.4, Combined α 0.2]
    options = [('none',0.2), ('ordinary',0.2),
               ('mixup_only',0.05), ('mixup_only',0.2), ('mixup_only',0.4),
               ('mixup_ordinary',0.2)]
    for condition, alpha in options:
        for seed in (90,91):
            yield RunConfig(dataset=a.dataset, fraction=10, condition=condition,
                            seed=seed, epochs=a.epochs, alpha=alpha,
                            workers=a.workers, phase='calibration')


def execute_many(configs, a):
    configs = list(configs)
    needed = []
    for cfg in configs:
        path = run_dir(a.workspace, cfg)
        complete = (path/'summary.json').exists()
        print(f'{"DONE" if complete and not a.force else "PENDING"}  '
              f'{cfg.dataset} {cfg.fraction}% {cfg.condition} seed={cfg.seed} '
              f'alpha={cfg.alpha} epochs={cfg.epochs} -> {path}')
        if not complete or a.force:
            needed.append(cfg)
    print(f'Total {len(configs)}; {len(needed)} pending')
    if a.dry_run:
        return
    if a.max_runs is not None:
        if a.max_runs < 0:
            raise ValueError('--max-runs must be >= 0')
        needed = needed[:a.max_runs]
    for cfg in needed:
        train_one(cfg, a.workspace, a.data_root, device_name=a.device,
                  download=not a.offline, force=a.force)


def do_lock(a):
    path = a.workspace/'protocol_lock.json'
    if path.exists():
        raise RuntimeError(f'Already locked; DO NOT overwrite lock after training: {path}')
    if any((a.workspace/'runs'/'final').rglob('summary.json')):
        raise RuntimeError('Final runs already exist; cannot introduce new lock')
    if min(a.alpha_cifar10, a.alpha_fashion_mnist) <= 0:
        raise ValueError('alpha must be positive')
    lock = {'protocol_version':1, 'epochs':a.epochs, 'alpha':{
              'cifar10':a.alpha_cifar10,'fashion_mnist':a.alpha_fashion_mnist},
            'lr':a.lr, 'batch_size':a.batch_size, 'momentum':0.9,
            'weight_decay':0.0005, 'workers':a.workers, 'neighbor_k':a.neighbor_k,
            'seeds':[0,1,2,3], 'fractions':list(FRACTIONS),
            'conditions':['none','ordinary','mixup_only','mixup_ordinary'],
            'local_variant':not a.skip_local,
            'split_policy':'89 percent train pool, 1 percent fixed val, 10 percent new holdout from original training set',
            'primary_metric':'paired holdout accuracy difference: mixup_only minus none',
            'secondary_metric':'macro-F1, mixed+ordinary minus ordinary; NLL/ECE/Brier'}
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(lock,indent=2)+'\n')
    print('PROTOCOL LOCKED; do not change without recording a new study version:\n',path)
    print(json.dumps(lock,indent=2))


def handle_holdout(a):
    lock = locked_config(a.workspace)
    finished = a.workspace/'reports'/'holdout_audit.json'
    if finished.exists():
        print(f'Holdout has already been evaluated; refusing repeat: {finished}')
        return
    configs=[]
    for dataset in DATASETS:
        for fraction in FRACTIONS:
            configs.extend(configs_for_stage(a.workspace, dataset, fraction,
                                             workers=lock['workers']))
        if lock['local_variant']:
            for fraction in (5,10):
                configs.extend(configs_for_stage(a.workspace, dataset, fraction,
                                                 phase='variant', workers=lock['workers']))
    missing = [str(run_dir(a.workspace,cfg)) for cfg in configs if
               not (run_dir(a.workspace,cfg)/'summary.json').exists()]
    print(f'Holdout gate: {len(configs)-len(missing)}/{len(configs)} training runs complete.')
    if missing:
        print('First missing runs:\n'+'\n'.join(missing[:10]))
        raise RuntimeError('Cannot evaluate holdout until ALL predeclared runs are complete')
    if a.dry_run:
        return
    if not a.confirm_final:
        raise RuntimeError('Explicitly pass --confirm-final to evaluate holdout ONCE')
    rows = []
    for cfg in configs:
        result = holdout_one(cfg, a.workspace, a.data_root,
                             device_name=a.device, download=not a.offline)
        rows.append(result)
    folder = a.workspace/'reports'
    write_csv(folder/'holdout_per_run.csv', rows)
    finished.write_text(json.dumps({
        'protocol':lock,'evaluated_at_unix':time.time(),
        'number_of_runs':len(rows),
        'note':'Only one holdout evaluation; earlier official test sets were already viewed in the pilot.'
    },indent=2)+'\n')
    print('Holdout evaluated ONCE ->',folder/'holdout_per_run.csv')
    final_aggregate(a.workspace, split='holdout')


def main():
    a = command_args()
    if a.cmd=='calibrate':
        execute_many(list_calibration(a),a)
        if not a.dry_run:
            report_calibration(a.workspace)
    elif a.cmd=='train':
        cfg=RunConfig(a.dataset,a.fraction,a.condition,a.seed,epochs=a.epochs,
                      alpha=a.alpha,lr=a.lr,batch_size=a.batch_size,workers=a.workers)
        train_one(cfg,a.workspace,a.data_root,device_name=a.device,
                  download=not a.offline,force=a.force)
    elif a.cmd=='calibration-report':
        report_calibration(a.workspace,a.dataset)
    elif a.cmd=='lock':
        do_lock(a)
    elif a.cmd in ('stage','local-stage'):
        lock=locked_config(a.workspace)
        if a.workers!=lock['workers']:
            raise RuntimeError(f'Use --workers {lock["workers"]} as specified by protocol lock')
        if a.cmd=='local-stage':
            if a.fraction not in (5,10) or not lock['local_variant']:
                raise RuntimeError('Local variant must be locked and only uses 5%/10%')
            phase='variant'
        else:
            phase='final'
        configs=list(configs_for_stage(a.workspace,a.dataset,a.fraction,
                                      phase=phase,workers=lock['workers']))
        execute_many(configs,a)
        if not a.dry_run:
            stage_report(a.workspace,a.dataset,a.fraction,phase=phase,workers=lock['workers'])
    elif a.cmd=='report':
        lock=locked_config(a.workspace)
        stage_report(a.workspace,a.dataset,a.fraction,phase=a.phase,workers=lock['workers'])
    elif a.cmd=='intrusion':
        intrusion_proxy(a.workspace,a.dataset,a.fraction,a.seed,a.data_root,n=a.n,
                        alpha=a.alpha,device_name=a.device,
                        download=not a.offline,workers=a.workers)
    elif a.cmd=='holdout':
        handle_holdout(a)
    elif a.cmd=='analyze':
        final_aggregate(a.workspace,split=a.split,phase=a.phase)
    elif a.cmd=='plots':
        make_plots(a.workspace,split=a.split,phase=a.phase)
    elif a.cmd=='compare-local':
        compare_local_validation(a.workspace)


if __name__=='__main__':
    main()
