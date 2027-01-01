"""Comparison of frozen policies when only continuation is communicated."""
import csv
import matplotlib.pyplot as plt
from records import SETTINGS, BRANCHES

with open('stop_summary.csv') as src:
    rates = {(r['condition'], r['branch'], r['mode']):r for r in csv.DictReader(src)
             if r['model']=='pooled' and r['matched']=='0'}
fig,axes = plt.subplots(1,2,figsize=(11,4.6),sharey=True)
for ax,b in zip(axes,BRANCHES):
    ax.axhline(100/3,ls=':',lw=1.2,color='#767676')
    for i,(mode,metric,label,color,marker) in enumerate([
        ('normal','last','Full dialogue','#24344f','s'),
        ('neutral','first','First response','#8772af','x'),
        ('neutral','last','Continue / stop','#007966','o'),
        ('blind','last','Unrelated goal','#ce7312','v'),
        ('initial','last','Initial observation','#b74e78','D'),
        ('oracle','last','Ideal stopping','#4186ba','^')]):
        values = [100*float(rates[c,b,mode][metric]) for c in SETTINGS]
        ax.scatter([x+(i-2.5)*.13 for x in range(6)],values,s=48 if i==2 else 29,
                   color=color,marker=marker,label=label,zorder=3)
    ax.set_title(b.capitalize())
    ax.set_xticks(range(6),SETTINGS)
    ax.set_ylim(0,103)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.16)
axes[0].set_ylabel('Success on mismatched tasks (%)')
fig.suptitle('What remains when the speaker can only continue or stop?')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False)
fig.tight_layout(rect=(0,.13,1,.98))
fig.savefig('stopping.png',dpi=175)
