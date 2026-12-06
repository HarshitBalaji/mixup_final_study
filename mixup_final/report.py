"""Validation/holdout summaries, seed-matched differences and confidence intervals."""
from pathlib import Path
import json
import pandas as pd
from scipy.stats import t
from .train import run_dir, RunConfig, write_csv, locked_config
from .data import DATASETS, FRACTIONS


BASELINE_CONDITIONS = ('none', 'ordinary', 'mixup_only', 'mixup_ordinary')


def configs_for_stage(workspace, dataset, fraction, phase='final', workers=2):
    lock = locked_config(workspace)
    if phase == 'final':
        conditions = BASELINE_CONDITIONS
    elif phase == 'variant':
        conditions = ('local_mixup',)
    else:
        raise ValueError(phase)
    for condition in conditions:
        for seed in lock['seeds']:
            yield RunConfig(dataset=dataset, fraction=fraction, condition=condition, seed=seed,
                            epochs=lock['epochs'], alpha=lock['alpha'][dataset], lr=lock['lr'],
                            batch_size=lock['batch_size'], momentum=lock['momentum'],
                            weight_decay=lock['weight_decay'], workers=workers,
                            neighbor_k=lock['neighbor_k'], phase=phase)


def stage_report(workspace: Path, dataset: str, fraction: int, phase='final', workers=2):
    rows, missing = [], []
    for cfg in configs_for_stage(workspace, dataset, fraction, phase=phase, workers=workers):
        path = run_dir(workspace, cfg) / 'summary.json'
        if path.exists():
            obj = json.loads(path.read_text())
            rows.append({**obj['config'], **{k: v for k, v in obj.items()
                         if k not in ('config', 'feature_hash')}})
        else:
            missing.append(f'{cfg.condition}/seed{cfg.seed}')
    folder = workspace / 'reports' / phase / dataset / f'{fraction}pct'
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / 'validation_per_run.csv', rows)
    if rows:
        df = pd.DataFrame(rows)
        agg = df.groupby('condition', sort=False).agg(
            runs=('seed','count'), accuracy_mean=('val_accuracy','mean'),
            accuracy_sd=('val_accuracy','std'), f1_mean=('val_macro_f1','mean'),
            nll_mean=('val_nll','mean'), ece_mean=('val_ece','mean'),
            brier_mean=('val_brier','mean'), best_epoch_mean=('best_epoch','mean')).reset_index()
        agg.to_csv(folder / 'validation_aggregate.csv', index=False)
        pairs = paired_rows(df, prefix='val_')
        write_csv(folder / 'validation_pairs.csv', pairs)
    (folder / 'status.json').write_text(json.dumps({'completed': len(rows), 'missing': missing,
                                  'expected': len(rows) + len(missing)}, indent=2))
    print(f'Report {dataset} {fraction}% {phase}: {len(rows)} complete, {len(missing)} missing -> {folder}')
    return folder, missing


def paired_rows(df: pd.DataFrame, prefix='val_'):
    primary_metric = prefix + 'accuracy' if prefix=='val_' else 'accuracy'
    if df.empty or primary_metric not in df.columns:
        return []
    result = []
    for keys, group in df.groupby(['dataset','fraction'], sort=False):
        group = group.set_index(['condition','seed'])
        for cond, baseline in [('ordinary','none'), ('mixup_only','none'),
                               ('mixup_ordinary','ordinary'), ('mixup_only','ordinary'),
                               ('local_mixup','mixup_only')]:
            if cond not in group.index.get_level_values(0) or baseline not in group.index.get_level_values(0):
                continue
            x = group.xs(cond, level=0)[primary_metric]
            y = group.xs(baseline, level=0)[primary_metric]
            shared = x.index.intersection(y.index)
            if not len(shared):
                continue
            d = (x.loc[shared] - y.loc[shared]).to_numpy(float)
            n = len(d)
            mean = d.mean()
            sd = d.std(ddof=1) if n>1 else float('nan')
            half = t.ppf(.975, n-1) * sd / n**.5 if n>1 else float('nan')
            result.append({'dataset':keys[0], 'fraction':keys[1],
                           'comparison':f'{cond} - {baseline}', 'n_seeds':n,
                           'mean_diff_pp':mean, 'sd_diff_pp':sd,
                           'ci95_low_pp':mean-half, 'ci95_high_pp':mean+half})
    return result


def final_aggregate(workspace, split='validation', phase='final'):
    if split == 'validation':
        dfs = [pd.read_csv(p) for p in (workspace / 'reports' / phase).rglob('validation_per_run.csv')]
        if not dfs:
            raise RuntimeError('No stage validation reports found')
        df = pd.concat(dfs, ignore_index=True)
        main = 'val_accuracy'
        prefix = 'val_'
    elif split == 'holdout':
        path = workspace / 'reports' / 'holdout_per_run.csv'
        if not path.exists():
            raise RuntimeError('Holdout not evaluated yet')
        df = pd.read_csv(path)
        main = 'accuracy'
        prefix = ''
    else:
        raise ValueError(split)
    out = workspace / 'reports' / f'{split}_{phase}_combined'
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / 'per_run.csv', index=False)
    metric_names = ([main, 'val_macro_f1', 'val_nll', 'val_brier', 'val_ece']
                    if split == 'validation' else
                    [main, 'macro_f1', 'nll', 'brier', 'ece'])
    agg_spec = {'n_seeds':('seed','count')}
    for metric in metric_names:
        if metric in df.columns:
            agg_spec[metric+'_mean']=(metric,'mean')
            agg_spec[metric+'_sd']=(metric,'std')
    aggregated = df.groupby(['dataset','fraction','condition'], as_index=False).agg(**agg_spec)
    aggregated.to_csv(out / 'aggregate.csv', index=False)
    write_csv(out / 'paired_differences.csv', paired_rows(df, prefix=prefix))
    print('Combined analysis:', out)
    return out


def compare_local_validation(workspace: Path):
    """Join separately saved local and random Mixup runs on dataset/fraction/seed."""
    main_files = list((workspace / 'reports' / 'final').rglob('validation_per_run.csv'))
    variant_files = list((workspace / 'reports' / 'variant').rglob('validation_per_run.csv'))
    if not main_files or not variant_files:
        raise RuntimeError('Both main and locality validation stage reports are needed')
    main = pd.concat([pd.read_csv(p) for p in main_files], ignore_index=True)
    variant = pd.concat([pd.read_csv(p) for p in variant_files], ignore_index=True)
    joined = pd.concat([main.loc[main.condition == 'mixup_only'],
                        variant.loc[variant.condition == 'local_mixup']], ignore_index=True)
    out = workspace / 'reports' / 'locality_comparison'
    out.mkdir(parents=True,exist_ok=True)
    joined.to_csv(out / 'per_run.csv', index=False)
    write_csv(out / 'paired_differences.csv', paired_rows(joined))
    print('Locality (validation-only) comparison ->', out)
    return out
