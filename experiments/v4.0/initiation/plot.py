"""Optional figure using only published exploration tables."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent
with (ROOT/'explore_summary.csv').open() as src:
    data = [r for r in csv.DictReader(src)
            if r['required'] == r['own'] == r['matched'] == '0' and int(r['rounds']) > 0]
with (ROOT/'explore_decisions.csv').open() as src:
    pairs = [r for r in csv.DictReader(src) if r['difference']]

plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'text.color':'#182d41',
                     'xtick.color':'#304860','ytick.color':'#304860',
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.edgecolor':'#c7d0db'})
navy, teal, red = '#334d84','#00766d','#ba4e17'
fig, axes = plt.subplots(2,2,figsize=(12,7.1))
fig.subplots_adjust(left=.065,right=.972,bottom=.14,top=.815,hspace=.5,wspace=.15)
lower = sum(int(r['difference']) < 0 for r in pairs)
fig.text(.065,.93,f'{len(pairs)} 組中 {lower} 組で、初期のみ開始必須の最終成功率が自由条件を下回った',
         fontsize=16,weight='bold')
fig.text(.065,.875,'初期不一致・他者の自由評価   ｜   曲線は集団平均、網掛けは介入期間、横軸は 35 巡以降の学習巡数（対数目盛）',fontsize=10)
ticks = [35,100,300,1000,3000,10000]
for ax, label, columns in zip(axes.flat, ['成功率（%）','無発話率（%）','話者の目標の区別 D と聞き手の到達しやすさ B（%）'],
                              [('first',),('silent',),('D','B')]):
    ax.set_title(label,loc='left',fontsize=11,pad=8)
    ax.set_xscale('log')
    ax.set_xlim(31,11800)
    ax.set_xticks(ticks, [f'{n:,}' for n in ticks])
    ax.minorticks_off()
    ax.axvspan(30,3000,color='#f1f4f7',zorder=-2)
    ax.axvline(3000,color='#94a3b2',ls=':',lw=1.15)
    for k,color,mark in [('0',navy,'o'),('3000',teal,'s')]:
        series = [r for r in data if r['k']==k]
        for col in columns:
            ax.plot([int(r['rounds']) for r in series],[100*float(r[col]) for r in series],
                    color=color,ls='--' if col=='B' else '-',lw=1.8,
                    marker=None if col=='B' else mark,ms=4)
    ax.set_ylim(0,100)
    ax.set_yticks(range(0,101,20))
ax = axes[1,1]
ax.set_title('10,000 巡の成功率差（初期のみ必須 − 自由、ポイント）',loc='left',fontsize=11,pad=8)
diff = [int(r['difference'])/38.4 for r in pairs]
ax.bar(range(len(pairs)),diff,color='#455875',width=.68)
ax.axhline(0,color='#788697',lw=.85)
ax.axhline(5,color=red,ls=':',lw=1.6)
ax.set_xticks(range(len(pairs)),[r['seed'] for r in pairs],fontsize=8)
ax.set_xlabel('乱数種',labelpad=3)
for ax in axes.flat:
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',color='#dde3ed',lw=.75)
    ax.set_axisbelow(True)
fig.legend([Line2D([],[],color=navy,marker='o'),Line2D([],[],color=teal,marker='s'),
            Line2D([],[],color='#405364'),Line2D([],[],color='#405364',ls='--'),
            Line2D([],[],color=red,ls=':')],
           ['自由','初期のみ開始必須','左下の実線は D','左下の破線は B','右下の改善基準 ＋5 ポイント'],
           ncol=5,frameon=False,loc='lower center',bbox_to_anchor=(.5,.008))
fig.savefig(ROOT/'explore.png',dpi=145)
