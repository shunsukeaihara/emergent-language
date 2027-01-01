"""Draw the exploration figure using the published population-level data."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT/f'explore_{name}.csv').open() as src:
        return list(csv.DictReader(src))


def draw():
    populations = read('summary')
    sizes = sorted({int(r['size']) for r in populations})
    seeds = [int(r['seed']) for r in read('decisions')]
    final = {int(r['size']):r for r in populations if r['rounds']=='10000'}
    scores = {(int(r['seed']),int(r['size'])):100*int(r['last'])/int(r['n'])
              for r in read('runs') if r['own']==r['matched']=='0' and r['rounds']=='10000'}
    colors = ['#315690','#018474','#c36519','#844d91']
    marks = ['o','s','^','D']
    ink = '#172e43'
    plt.rcParams.update({'font.family':'Noto Sans CJK JP','font.size':10,'text.color':ink,
                         'xtick.color':'#375367','ytick.color':'#375367',
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.edgecolor':'#c3d2de'})
    fig,axes = plt.subplots(2,2,figsize=(12.4,8.1))
    fig.subplots_adjust(left=.08,right=.963,bottom=.09,top=.815,wspace=.23,hspace=.5)
    fig.text(.075,.935,'対話相手を 1 人から 8 人に増やしたときの学習結果',size=17,weight='bold')
    fig.text(.075,.89,'実験 4　人数の比較    ｜    初期不一致・他者との対話     ・     各人 10,000 更新     ・     乱数種をそろえた 8 組の比較',size=10)
    for ax in axes.flat:
        ax.set_axisbelow(True)
        ax.grid(axis='y',lw=.7,color='#dce4eb')
        ax.tick_params(length=0,pad=6)
        ax.set_ylim(0,102)
        ax.set_yticks(range(0,101,20))
    ax = axes[0,0]
    ax.set_title('学習中の最終成功率（集団平均、%）',loc='left',fontsize=12,pad=10)
    for n,color,marker in zip(sizes,colors,marks):
        curve = sorted((int(r['rounds']),100*float(r['last'])) for r in populations
                       if int(r['size'])==n and int(r['rounds'])>0)
        ax.plot(*zip(*curve),color=color,lw=1.8,marker=marker,ms=4.8,label=f'{n} 人')
    ticks=[35,100,300,1000,3000,10000]
    ax.set_xscale('log')
    ax.set_xlim(30,12300)
    ax.set_xticks(ticks,[f'{v:,}' for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel('学習の巡数（対数目盛）')
    ax.legend(frameon=False,ncol=2,loc='lower right')
    ax = axes[0,1]
    ax.set_title('10,000 巡後の最終成功率（種別、%）',loc='left',fontsize=12,pad=10)
    ax.set_xlim(0,len(seeds))
    ax.set_ylim(len(sizes),0)
    ax.set_yticks([i+.5 for i in range(len(sizes))],[f'{n} 人' for n in sizes])
    ax.set_xticks([j+.5 for j in range(len(seeds))],seeds)
    ax.set_xlabel('乱数種')
    ax.grid(False)
    ax.spines['bottom'].set_visible(False)
    for i,n in enumerate(sizes):
        for j,seed in enumerate(seeds):
            s = scores.get((seed,n))
            color = '#f1f4f7' if s is None else '#d9efe9' if s>=90 else '#fbe5d5'
            ax.add_patch(Rectangle((j,i),1,1,fc=color,ec='white',lw=2))
            ax.text(j+.5,i+.5,'—' if s is None else f'{s:.2f}',ha='center',va='center',fontsize=9)
    for j,(label,color) in enumerate([('90% 以上','#d9efe9'),('90% 未満','#fbe5d5')]):
        ax.text(.68+.18*j,1.069,label,fontsize=8.5,transform=ax.transAxes,
                bbox=dict(facecolor=color,edgecolor='none',pad=2.5))
    for ax,title,series in [
        (axes[1,0],'10,000 巡後の成功率（%）',
         [('first','初回応答後','#48639b'),('fast','T ≤ 6 で終了し成功','#148571'),
          ('last','対話終了時','#293951')]),
        (axes[1,1],'同じ第一声に対する停止状態の一致率（%）',
         [('same_listener','同じ聞き手に再提示','#48639b'),
          ('other_listener','別の聞き手に提示','#148571')])]:
        ax.set_title(title,loc='left',fontsize=12,pad=10)
        ns = sizes if ax is axes[1,0] else sizes[1:]
        ax.set_xticks(range(len(ns)),[f'{n} 人' for n in ns])
        ax.set_xlabel('集団の人数')
        width = .8/len(series)
        for j,(col,label,color) in enumerate(series):
            vals = [100*float(final[n][col]) for n in ns]
            bars = ax.bar([i+(j-(len(series)-1)/2)*width for i in range(len(ns))],
                          vals,color=color,width=.93*width,label=label)
            ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=8.5)
        ax.set_ylim(0,125)
        ax.legend(frameon=False,ncol=len(series),fontsize=9,loc='upper center',
                  bbox_to_anchor=(.5,1.03),columnspacing=1.15,handlelength=1.2)
    fig.savefig(ROOT/'explore.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    draw()
