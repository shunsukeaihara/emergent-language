"""Render the comparison for matched complete populations using saved CSVs."""
import csv
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from summarize_curves import POINTS


def load(name):
    with open(name) as source:
        return {(r['model'], r['seed'], int(r['rounds'])): r for r in csv.DictReader(source)
                if not r.get('interrupted')}


baseline, limited = load('curves.csv'), load('limited.csv')
pairs = load('limited_pairs.csv')
assert pairs.keys() == baseline.keys() & limited.keys()
groups = {(m, seed) for m, seed, t in pairs if t == POINTS[-1]}
assert len(pairs) == len(groups) * len(POINTS)

plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'font.size': 11,
                     'text.color': '#172f40', 'axes.labelcolor': '#172f40',
                     'xtick.color': '#46586a', 'ytick.color': '#46586a'})
fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
fig.subplots_adjust(left=.10, bottom=.14, top=.80, right=.96, hspace=.16, wspace=.1)
fig.text(.047, .925, '打ち切りの有無と課題の成功率', size=19, weight='bold')
fig.text(.047, .875, f'両条件を完走した同じ {len(groups)} 組の平均   |   初期不一致・各分岐 3,840 件／集団')
for j, (branch, title) in enumerate([('other', '他者に依頼'), ('self', '自分の発話を聞く')]):
    axes[0, j].set_title(title, size=13, pad=9)
    for i, metric in enumerate(['rate', 'fast_rate']):
        ax = axes[i, j]
        ax.set_xscale('log')
        ax.set_xticks(POINTS, ['35', '100', '300', '1千', '3千', '1万'])
        ax.set_ylim(-.025, 1.025)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.minorticks_off()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis='y', color='#d6dfe6', linewidth=.8)
        if i:
            ax.axhline(.9, color='#787e84', ls=':', lw=1.2)
        for data, name, color, style in [(baseline, '上限なし', '#586c85', '--'),
                                         (limited, '発話 16・対話 64', '#b64416', '-')]:
            y = [mean(float(data[m, s, t][branch+'_'+metric]) for m, s in groups)
                 for t in POINTS]
            ax.plot(POINTS, y, color=color, marker='o', ls=style,
                    lw=2, ms=5, label=name, mfc='white' if data is baseline else color)
axes[0, 0].set_ylabel('自然終了時の成功率', labelpad=10)
axes[1, 0].set_ylabel('時間内成功率（T ≤ 6）', labelpad=10)
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc='upper right',
           bbox_to_anchor=(.96, .969), frameon=False, fontsize=12)
fig.text(.52, .05, '学習の巡数（対数目盛）', ha='center')
fig.text(.96, .05, '下段の点線は目標 90%', ha='right', size=10)
fig.savefig('limited.png', dpi=150)
