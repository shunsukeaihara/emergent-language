"""Plot paired changes in final success from the saved summary."""
import csv
import matplotlib.pyplot as plt

from records import SETTINGS, BRANCHES

with open('effects.csv') as src:
    points = {(r['condition'],r['branch'],r['mode']):r for r in csv.DictReader(src)
              if r['model']=='pooled' and r['matched']=='0' and r['metric']=='last'}

fig, axes = plt.subplots(1,2,figsize=(10,4.5),sharey=True,layout='constrained')
for ax,branch in zip(axes,BRANCHES):
    ax.axhline(0,color='#687786',lw=1)
    ax.axhline(5,color='#687786',lw=1,ls=':')
    for i,(mode,label,color) in enumerate([
            ('first','First','#4987ba'),('later','Later','#db8532'),
            ('all','All','#004c55'),('length','All, same length','#994882')]):
        rows = [points[c,branch,mode] for c in SETTINGS]
        ax.errorbar([x+(i-1.5)*.18 for x in range(6)],
                    [100*float(r['mean']) for r in rows],
                    yerr=[100*float(r['se']) for r in rows],
                    fmt='o',ms=5,capsize=3,label=label,color=color)
    ax.set_xticks(range(6),SETTINGS)
    ax.set_title(branch.capitalize())
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.15)
axes[0].set_ylabel('Normal − intervention (percentage points)')
axes[0].legend(frameon=False,fontsize=9)
fig.suptitle(f"Final success on mismatched tasks   |   {rows[0]['groups']} paired groups, mean ± SE")
fig.savefig('effects.png',dpi=180)
