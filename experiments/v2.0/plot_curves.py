"""Plot the saved observations only. Requires Matplotlib and a Japanese font."""
import csv
from statistics import mean
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib.lines import Line2D
from summarize_curves import POINTS, METHODS

with open('curves.csv') as f:
    rows = list(csv.DictReader(f))
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'font.size': 11,
                     'text.color': '#152a3c', 'axes.labelcolor': '#152a3c',
                     'xtick.color': '#46586a', 'ytick.color': '#46586a'})
fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharey=True, sharex=True)
fig.subplots_adjust(top=.81, bottom=.14, left=.085, right=.97, wspace=.10, hspace=.14)
fig.text(.04, .935, '学習期間と課題の成功率', size=19, weight='bold')
fig.text(.04, .886, '初期不一致の課題  |  各構成の完走集団の平均  |  二個体・対話のみ', size=11)
colors = ['#006c82', '#c5531d']
for j, name in enumerate(['生成 RNN ＋ MAP', '列のエネルギー ＋ 条件付き平均', '可逆変換 ＋ 逆変換']):
    axes[0, j].set_title(name, fontsize=12, pad=10)
    for i, measure in enumerate(['last', 'fast']):
        ax = axes[i, j]
        ax.set_xscale('log')
        ax.set_xticks(POINTS, ['35', '100', '300', '1千', '3千', '1万'])
        ax.set_ylim(-.02, 1.02)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        ax.minorticks_off()
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
        ax.grid(axis='y', color='#d6dfe6', linewidth=.8)
        if i:
            ax.axhline(.9, color='#787e84', ls=':', lw=1.2)
        for control in [1, 0]:
            m = METHODS[2*j+control]
            complete = {r['seed'] for r in rows if r['model'] == m and not r['interrupted']}
            for b, color in zip(['other', 'self'], colors):
                y = []
                for t in POINTS:
                    group = [r for r in rows if r['model'] == m and int(r['rounds']) == t
                             and r['seed'] in complete]
                    assert len(group) == len(complete) and complete
                    y.append(mean(int(r[b+'_'+measure])/int(r[b+'_n']) for r in group))
                ax.plot(POINTS, y, color=color, ls='--' if control else '-',
                        marker='o', mfc='white' if control else color, ms=4, lw=1.8)
axes[0, 0].set_ylabel('自然終了時の成功率', labelpad=12)
axes[1, 0].set_ylabel('時間内成功率（T ≤ 6）', labelpad=12)
fig.legend([Line2D([], [], color=c, ls=l, lw=2) for c, l in
            [(colors[0], '-'), (colors[1], '-'), ('#263848', '-'), ('#263848', '--')]],
           ['他者', '自己', '各方式の代表', '独立 RNN 対照'], loc='upper right',
           bbox_to_anchor=(.98, .965), ncol=2, frameon=False)
fig.text(.51, .046, '学習の巡数（対数目盛）', ha='center')
fig.text(.97, .046, '下段の点線は時間内成功率の目標 90%', ha='right', size=10)
fig.savefig('curves.png', dpi=150)
