"""Render overlap by intervention from the frozen exchange summary."""
import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

with open('exchange_summary.csv') as src:
    rows = {r['condition']: r for r in csv.DictReader(src) if r['model'] == 'all'}
order = ['2D', '3D', '2S', '3S', '2B', '3B']
assert all(int(rows[key]['populations']) == 23 for key in order)
plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'font.size': 11,
                     'text.color': '#183342', 'axes.labelcolor': '#183342',
                     'xtick.color': '#405b6a', 'ytick.color': '#405b6a'})
fig, axes = plt.subplots(1, 3, figsize=(12, 5.8), sharey=True)
fig.subplots_adjust(left=.185, right=.97, top=.73, bottom=.22, wspace=.16)
fig.text(.035, .91, '第一声を交換したときの操作分布の重なり', fontsize=19, weight='bold')
fig.text(.035, .84, '10,000 巡後・共通の 23 組の平均    |    100% で分布が完全に一致')
labels = ['対話一組　　2 個体', '3 個体', '対話＋自己行動　　2 個体', '3 個体',
          '対話二組　　2 個体', '3 個体']
axes[0].set_yticks(range(6), labels)
axes[0].set_ylim(5.6, -.6)
for ax, (title, key) in zip(axes, [('発話を交換　初手', 'swap'),
                                    ('発話を交換　応答終了時', 'swap_end'),
                                    ('聞き手を交代　初手', 'listener')]):
    ax.set_title(title, fontsize=12, pad=14, weight='bold')
    ax.set_xlim(0, 1)
    ax.set_xticks([0, .5, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    ax.grid(axis='x', color='#dbe6eb')
    for y in [1.5, 3.5]:
        ax.axhline(y, color='#dbe6eb', lw=1)
    for y, c in enumerate(order):
        value = float(rows[c][key])
        color = ['#007682', '#b64915'][y % 2]
        ax.barh(y, value, .53, color=color, alpha=.14)
        ax.plot(value, y, 'o', color=color, ms=6)
        inside = value > .7
        ax.annotate(f'{value:.1%}', (value, y), xytext=(-8 if inside else 8, 0),
                    textcoords='offset points', va='center', ha='right' if inside else 'left',
                    color=color, weight='bold')
fig.text(.035, .081, '左・中央　同じ聞き手に本人と相手の第一声を与える。両者が同じ記号列を発した場合も含む。', fontsize=10)
fig.text(.035, .036, '右　　　　同じ第一声を発話者本人と相手に与える。各比較は初期状態と目標を固定し、無発話・未完了を除く。', fontsize=10)
fig.savefig('exchange.png', dpi=160)
