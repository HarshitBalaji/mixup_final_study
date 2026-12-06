"""Publication-ready study plots (only from explicitly selected split)."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def make_plots(workspace: Path, split='validation', phase='final'):
    folder=workspace/'reports'/f'{split}_{phase}_combined'
    agg=folder/'aggregate.csv'
    paired=folder/'paired_differences.csv'
    if not agg.exists():
        raise RuntimeError('Run analyze before plotting')
    df=pd.read_csv(agg)
    metric=('val_accuracy' if split=='validation' else 'accuracy')
    for dataset, group in df.groupby('dataset',sort=False):
        fig, ax=plt.subplots(figsize=(9,5.2))
        for cond, data in group.groupby('condition',sort=False):
            data=data.sort_values('fraction')
            ax.errorbar(data['fraction'],data[metric+'_mean'],yerr=data[metric+'_sd'].fillna(0),
                        marker='o',capsize=3,label=cond)
        ax.set_title(f'{dataset}: {split} accuracy by labelled fraction')
        ax.set(xlabel='Percent of training pool labelled',ylabel='Top-1 accuracy (%)')
        ax.set_xticks([5,10,25,50,100]);ax.grid(alpha=.25);ax.legend()
        fig.tight_layout()
        fig.savefig(folder/f'{dataset}_accuracy.png',dpi=160)
        plt.close(fig)
    if paired.exists():
        diff=pd.read_csv(paired)
        if len(diff):
            for dataset, group in diff.groupby('dataset',sort=False):
                fig,ax=plt.subplots(figsize=(9,5.2))
                for comparison,vals in group.groupby('comparison',sort=False):
                    vals=vals.sort_values('fraction')
                    center=vals['mean_diff_pp']
                    yerr=[(center-vals['ci95_low_pp']).fillna(0),
                          (vals['ci95_high_pp']-center).fillna(0)]
                    ax.errorbar(vals['fraction'],center,yerr=yerr,
                                marker='o',capsize=3,label=comparison)
                ax.axhline(0,linestyle='--',linewidth=1)
                ax.set_title(f'{dataset}: paired {split} accuracy differences (exploratory 95% CIs)')
                ax.set(xlabel='Percent of training pool labelled',ylabel='Accuracy difference (percentage points)')
                ax.set_xticks([5,10,25,50,100]);ax.grid(alpha=.25);ax.legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(folder/f'{dataset}_paired_differences.png',dpi=160)
                plt.close(fig)
    print('Plots saved:',folder)
