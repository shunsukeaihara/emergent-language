"""Optional visualization of stored evaluations. Requires matplotlib and Noto Sans CJK JP."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
curves = defaultdict(dict)
with (root/'long_runs.csv').open() as file:
    for row in csv.DictReader(file):
        if row['own']==row['matched']=='0':
            curves[int(row['limit']),int(row['seed'])][int(row['rounds'])] = 100*int(row['last'])/int(row['n'])

plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':12,'text.color':'#182c3c',
                     'axes.labelcolor':'#182c3c','xtick.color':'#475969','ytick.color':'#475969'})
fig, axes = plt.subplots(1,3,figsize=(15,5),sharey=True,layout='constrained')
for ax,limit,color in zip(axes,(10,64,128),('#5c4986','#006b79','#a34020')):
    runs = [c for (t,_),c in curves.items() if t==limit]
    steps = sorted(runs[0])
    ax.set_title(f'対話の時間上限  {limit}    （{len(runs)} 集団）',loc='left',color=color,pad=14)
    ax.set(xlim=(0,40000),ylim=(0,100),xticks=[0,10000,20000,30000,40000],
           xticklabels=['0','1万','2万','3万','4万'],xlabel='学習の巡数')
    ax.grid(axis='y',color='#e3e7eb')
    ax.spines[:].set_visible(False)
    ax.axvspan(30000,40000,color='#eff4f7',zorder=-1)
    ax.axvline(10000,ls=':',lw=1.5,color='#8493a1')
    ax.axhline(90,ls='--',lw=1.2,color='#8493a1')
    for c in runs:
        ax.plot(steps,[c[t] for t in steps],color=color,alpha=.32,lw=1.4)
    ax.plot(steps,[mean(c[t] for c in runs) for t in steps],color=color,lw=3,marker='o',ms=4)
axes[0].set_ylabel('初期不一致・他者との最終成功率（%）')
fig.suptitle('16状態の格子での学習経過',fontsize=18,fontweight='bold')
fig.supxlabel('太線は平均、細線は各集団。縦の点線は従来の終了時点、網掛けは安定性の判定期間、横の破線は目標の90%。',fontsize=11)
fig.savefig(root/'long_curve.png',dpi=145)
