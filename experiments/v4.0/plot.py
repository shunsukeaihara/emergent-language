"""Optional plot from the two published exploration tables."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root = Path(__file__).resolve().parent
with (root/'explore_summary.csv').open() as src:
    data = [r for r in csv.DictReader(src) if r['matched'] == r['own'] == '0']
with (root/'explore_decisions.csv').open() as src:
    pairs = [r for r in csv.DictReader(src) if r['first']]

plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'font.size':10,
                     'text.color':'#182d41', 'xtick.color':'#304860',
                     'ytick.color':'#304860', 'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.spines.left':False,
                     'axes.edgecolor':'#c7d0db'})
fig, axes = plt.subplots(1, 3, figsize=(12.7, 4.6), sharey=True)
teal, navy, orange = '#00766d', '#385a96', '#be5319'
fig.subplots_adjust(left=.06, right=.98, top=.77, bottom=.24, wspace=.18)
fig.text(.06, .91, '一度の指示で目標を伝えられるか', weight='bold', fontsize=16)
fig.text(.06, .845, '初期不一致・他者成功率（%）    ｜    左と中央は集団平均、右は上限 2・再指示なしの各集団', fontsize=10)
for ax in axes:
    ax.set_ylim(0, 102)
    ax.set_yticks(range(0,101,20))
    ax.grid(axis='y', color='#e2e7ed', linewidth=.75)
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)
for ax, limit in zip(axes, ['2','16']):
    for repeat, key, color, marker, label in [
        ('0','first',teal,'o','再指示なし（初回＝最終）'),
        ('1','first',navy,'s','再指示ありの初回'),
        ('1','last',orange,'^','再指示ありの最終')]:
        rows = [r for r in data if r['limit']==limit and r['repeat']==repeat]
        x = [int(r['rounds']) for r in rows]
        ax.plot(x, [100*float(r[key]) for r in rows], color=color, marker=marker,
                lw=2, ms=5, label=label, zorder=3)
    ax.set_xscale('log')
    ax.set_xticks(x, [f'{t:,}' for t in x], fontsize=8.5)
    ax.set_title('発話上限 '+limit+' 記号', fontsize=11, loc='left', pad=8)
    ax.set_xlabel('学習の巡数', labelpad=6)
ax = axes[2]
ax.set_title('10,000 巡での同長差し替え', fontsize=11, loc='left', pad=8)
for i, r in enumerate(pairs):
    a, b = 100*float(r['first']), 100*float(r['same_first'])
    ax.plot([i,i], [a,b], color='#99a9b8', lw=2)
    ax.scatter(i, a, s=36, color=teal, zorder=3)
    ax.scatter(i, b, s=31, facecolor='white', edgecolor='#653d7f', marker='D', zorder=4)
ax.set_xticks(range(len(pairs)), [r['seed'] for r in pairs], fontsize=9)
ax.set_xlim(-.6, len(pairs)-.4)
ax.set_xlabel('乱数種', labelpad=6)
for ax in [axes[0], axes[2]]:
    ax.axhline(200/3, color='#7b8795', ls=(0,(4,3)), lw=1)
handles, labels = axes[0].get_legend_handles_labels()
handles += [Line2D([],[], marker='D', ls='', mec='#653d7f', mfc='white'),
            Line2D([],[], ls='--', color='#7b8795', lw=1)]
labels += ['同長差し替え後','長さだけの上限（再指示なし・上限 2）']
fig.legend(handles, labels, loc='lower center', frameon=False, ncol=5,
           bbox_to_anchor=(.5,.018), fontsize=9, columnspacing=1.6)
fig.savefig(root/'explore.png', dpi=160)
