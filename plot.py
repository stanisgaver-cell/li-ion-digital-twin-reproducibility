"""График независимой проверки. Дополнительно нужен matplotlib."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from verify import EXP, metrics, residuals, series

observed = series(EXP / "input/Dyn4.csv")
archived = series(EXP / "model/Dyn4_val2.csv")
err = residuals(observed, archived)
late = [p for p in err if p[0] >= 1500]
total = metrics(err)
end = metrics(late)
times = [t/60 for t, *_ in err]
tmax = times[-1]
ink, muted, blue, red, green = "#152e42", "#4a6070", "#1466a0", "#c84c1a", "#007569"
plt.rcParams.update({"font.size": 11, "text.color": ink, "xtick.color": muted,
                     "ytick.color": muted, "axes.labelcolor": muted, "axes.titlecolor": ink})
fig, axes = plt.subplots(2, 2, figsize=(12, 7.3), gridspec_kw={"height_ratios":[1.45, 1]})
fig.subplots_adjust(left=.07, right=.97, bottom=.155, top=.77, hspace=.45, wspace=.18)
fig.text(.07, .928, "Контрольный разряд Dyn4", weight="bold", fontsize=21)
fig.text(.07, .878, "1 C   /   6,483 °C   /   7 410 отсчётов на общей временной сетке", color=muted)
for col, (name, unit, idx) in enumerate([("Напряжение на клеммах","В",0), ("Температура корпуса","°C",3)]):
    top, bottom = axes[:,col]
    for ax in (top, bottom):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=10)
        ax.set_xlim(0,tmax)
        ax.set_xticks([0,10,20,25,30,40,50])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}".replace(".",",")))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe4e9", linewidth=.7)
        ax.axvspan(25,tmax,facecolor="#e8f5f2",zorder=-2)
        ax.axvline(25, color=green, linestyle=":", linewidth=1.3)
    top.set_title(f"{name}, {unit}", loc="left", fontsize=13, weight="bold", pad=10)
    top.plot(times, [r[col+1] for r in observed], color=blue, lw=2.2, label="Опыт")
    top.plot(times, [p[col+1]+e[col+1] for p,e in zip(observed,err)], color=red,
             lw=1.9, linestyle="--", label="Модель")
    top.tick_params(labelbottom=False)
    bottom.set_title(f"Модель минус опыт, {unit}", loc="left", fontsize=12, pad=8)
    bottom.axhline(0,color=muted,lw=.8)
    bottom.plot(times, [p[col+1] for p in err], color=ink, lw=1.65)
    bottom.set_xlabel("Время, мин", fontsize=10)
    caption = f"RMSE за разряд  {total[idx]:.3f} {unit}    ·    при t ≥ 25 мин  {end[idx]:.3f} {unit}"
    fig.text(top.get_position().x0, .051, caption.replace(".",","), color=green, fontsize=10.4, weight="bold")
handles, labels = axes[0,0].get_legend_handles_labels()
fig.legend(handles, labels, frameon=False, loc="upper right", ncol=2,
           bbox_to_anchor=(.98,.97), handlelength=3)
fig.text(.97,.878,"Заливка отмечает интервал t ≥ 25 мин",ha="right",color=green)
out = Path(__file__).with_name("dyn4.png")
fig.savefig(out, dpi=145)
print(out)
