"""Plot four-way accuracies and paired comparisons from saved results."""
import csv
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
from factorial import CONTRASTS, METRICS


def final_rows(path, key):
    with open(path) as src:
        return {r[key]: r for r in csv.DictReader(src)
                if r['model'] == 'all' and r['rounds'] == '10000'}


plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'font.size': 11,
                     'text.color': '#183342', 'axes.labelcolor': '#183342',
                     'xtick.color': '#405b6a', 'ytick.color': '#405b6a'})
colors = ['#007682', '#c44b19']
headers = ['初回・他者', '初回・自己', '複数回・他者', '複数回・自己']
table = final_rows('factorial_accuracy.csv', 'condition')
fig, axes = plt.subplots(1, 4, figsize=(13, 5.1), sharey=True)
fig.subplots_adjust(left=.14, right=.97, top=.72, bottom=.16, wspace=.15)
fig.text(.04, .90, '個体数と自己行動による成功率の違い', fontsize=19, weight='bold')
fig.text(.04, .82, '10,000 巡後の初期不一致課題   |   6 構成で全条件を完走した 23 組の平均')
fig.legend([Line2D([], [], marker='o', color=c, linestyle='', ms=9) for c in colors],
           ['二個体', '三個体'], ncol=2, frameon=False, loc='upper right',
           bbox_to_anchor=(.98, .96))
axes[0].set_yticks([0, 1, 2], ['対話一組', '対話一組\n＋自己行動', '対話二組'])
axes[0].set_ylim(2.5, -.5)
for ax, metric, title in zip(axes, METRICS, headers):
    ax.set_title(title, pad=10)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .5, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=8)
    ax.grid(axis='x', color='#dbe6eb')
    for j, condition in enumerate(('D', 'S', 'B')):
        for n, offset, color in zip([2, 3], [-.15, .15], colors):
            p = float(table[f'{n}{condition}'][metric])
            y = j + offset
            ax.plot([0, p], [y, y], color=color, alpha=.25, lw=4)
            ax.plot(p, y, 'o', color=color, ms=7)
            right = p > .70
            ax.annotate(f'{p:.1%}', (p, y), xytext=(-9 if right else 9, 0),
                        textcoords='offset points', ha='right' if right else 'left',
                        va='center', color=color, weight='bold',
                        bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': .6})
fig.text(.04, .032, '二個体は各分岐 3,840 件／集団、三個体は 5,760 件／集団。打ち切りを含む。', fontsize=10)
fig.savefig('factorial_accuracy.png', dpi=150)

effects = final_rows('factorial_effects.csv', 'contrast')
assert list(effects) == list(CONTRASTS)
labels = ['対話一組', '対話＋自己行動', '対話二組', '二個体・対話数固定',
          '三個体・対話数固定', '二個体・総試行数固定', '三個体・総試行数固定',
          '対話数固定', '総試行数固定']
fig, ax = plt.subplots(figsize=(11.5, 7.4))
fig.subplots_adjust(left=.40, right=.98, top=.78, bottom=.09)
fig.text(.045, .92, '同じ構成・種で比較した成功率の差', fontsize=19, weight='bold')
fig.text(.045, .865, '単位はパーセントポイント。青は上昇、橙は低下。各行の平均は同じ 23 組から計算。')
ax.set_xlim(-.5, 3.5)
ax.set_ylim(8.5, -.5)
ax.set_xticks(range(4), headers)
ax.xaxis.tick_top()
ax.set_yticks(range(9), labels)
ax.spines[:].set_visible(False)
ax.tick_params(length=0, pad=9)
for i, (label, row) in enumerate(effects.items()):
    for j, k in enumerate(METRICS[:4]):
        value = 100*float(row[k])
        ax.add_patch(plt.Rectangle((j-.48, i-.46), .96, .92,
                                   color=colors[value < 0], alpha=min(.38, abs(value)/40+.035)))
        ax.text(j, i, f'{value:+.2f}', va='center', ha='center', weight='bold')
for y in [2.5, 6.5]:
    ax.axhline(y, lw=1, color='#b9cad1', clip_on=False)
for y, title in [(1, '三個体 − 二個体'), (4.5, '自己行動あり\n− 対話だけ'), (7.5, '自己行動の効果\n三個体 − 二個体')]:
    ax.text(-2.50, y, title, ha='center', va='center', weight='bold')
fig.text(.045, .026, '対話数固定では対話一組に自己行動を追加。総試行数固定では対話二組のうち一組を自己行動に置き換え。', fontsize=10)
fig.savefig('factorial_effects.png', dpi=150)
