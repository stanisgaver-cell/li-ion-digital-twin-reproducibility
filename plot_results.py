"""Графики идентификации и обучения RC по сохранённым результатам. Запуск без сети."""
import argparse
import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from rc import crossing
from verify import DATA, EXP, SYN, check_files, series, t3

ROOT = Path(__file__).resolve().parent
INK, MUTED, GRID = "#112f47", "#486277", "#dce5eb"
BLUE, ORANGE, TEAL = "#13639a", "#c84917", "#007669"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.titlecolor": INK, "axes.labelcolor": MUTED, "axes.titleweight": "bold",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.bottom": False, "axes.spines.left": False,
    "xtick.major.size": 0, "ytick.major.size": 0,
})


def dec(x, n=3):
    return f"{x:.{n}f}".replace(".", ",").replace("-", "−")


def integer(x):
    return f"{x:,}".replace(",", " ")


def stats(ref, pred):
    err = ref - pred
    mse = np.mean(err**2)
    return 1 - mse / np.var(ref), np.sqrt(mse), np.mean(np.abs(err))


def panel(rows, cols, title, caption, *, height=8, legend=(), ratios=None):
    fig, grid = plt.subplots(rows, cols, figsize=(13.6, height), squeeze=False,
                             gridspec_kw={"height_ratios": ratios})
    fig.subplots_adjust(left=.069, right=.972, top=1-1.42/height, bottom=.72/height,
                        wspace=.28, hspace=.66)
    fig.text(.069, 1-.44/height, title, size=20, weight="bold")
    fig.text(.069, 1-.78/height, caption, color=MUTED, size=11)
    if legend:
        handles = [Line2D([], [], lw=2.4, ls=style, color=color, label=name)
                   for name, color, style in legend]
        fig.legend(handles=handles, loc="upper right", ncol=len(legend), frameon=False,
                   bbox_to_anchor=(.98, 1-.16/height), fontsize=10, columnspacing=1.2)
    for ax in grid.flat:
        ax.tick_params(pad=6, labelsize=9.5)
        ax.grid(axis="y", color=GRID, lw=.8)
        ax.margins(x=.015, y=.1)
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
            axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))
    return fig, grid


def heading(ax, text):
    ax.set_title(text, fontsize=11, loc="left", pad=10)


def compare(ax, t, ref, pred):
    ax.plot(t, ref, lw=2.1, color=BLUE)
    ax.plot(t, pred, lw=1.6, ls="--", color=ORANGE)


def difference(ax, t, values):
    ax.axhline(0, color=MUTED, lw=.85)
    ax.fill_between(t, 0, values, color=TEAL, alpha=.10)
    ax.plot(t, values, lw=1.25, color=TEAL)


class Gallery:
    def __init__(self, path):
        self.path = path
        self.entries = []
        self.path.mkdir(exist_ok=True, parents=True)

    def save(self, fig, group, title, name):
        out = self.path / (name + ".png")
        fig.savefig(out, dpi=120, facecolor="white")
        plt.close(fig)
        self.entries.append({"group": group, "title": title, "file": out.name})

    def include(self, path, group, title):
        target = self.path / path.name
        if target.resolve() != path.resolve():
            shutil.copyfile(path, target)
        self.entries.append({"group": group, "title": title, "file": target.name})

    def finish(self):
        template = (ROOT / "gallery.html").read_text(encoding="utf-8")
        payload = json.dumps(self.entries, ensure_ascii=False).replace("<", r"\u003c")
        path = self.path / "index.html"
        path.write_text(template.replace("/* FIGURES */", payload), encoding="utf-8")
        print(f"Готово. Графиков — {len(self.entries)}. {path.resolve()}")


def profiles(base):
    for i in range(1, 3 if base == SYN else 4):
        path = base / "input" / f"Dyn{i}.csv"
        with path.open(encoding="utf-8-sig", newline="") as stream:
            row = next(csv.DictReader(stream, delimiter=";"))
        rate, temp = float(row["Icur"]), float(row["Tokr"])
        yield i, f"Dyn{i}   ·   {dec(rate, 1)} C   ·   {dec(temp, 1)} °C", series(path)


def identification(gallery, base, summary):
    chapter, stages = (3, 4) if base == SYN else (4, 9)
    curves = list(profiles(base))
    source = "Эталон" if base == SYN else "Опыт"
    label = "Синтетические данные" if base == SYN else "Стендовые данные"
    group = f"Глава {chapter} · идентификация"
    legend = [(source, BLUE, "-"), ("Полная модель", ORANGE, "--")]
    costs, calls = [], []
    for stage in range(1, stages + 1):
        report_path, = (base / "stages").glob(f"optimization_report_stage{stage}_*.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        calls.append(report["total_evaluations"])
        cost = 0.
        profiles_data = []
        for i, name, obs in curves:
            model = series(base / "model" / f"stage{stage}_Dyn{i}.csv")
            t, u, temp = np.asarray(obs).T
            tm, um, bm = np.asarray(model).T
            if t[0] < tm[0] or t[-1] > tm[-1]:
                raise ValueError(f"{name} выходит за границы расчёта")
            up, tp = np.interp(t, tm, um), np.interp(t, tm, bm)
            ru = stats(u, up)[1]
            rt = stats(temp, tp)[1]
            cost += ru**2 + .1*rt**2
            if base == EXP:
                cost += ((t3(obs)-t3(model))/300)**2
            profiles_data.append((name, t/60, u, temp, up, tp, ru, rt))
        costs.append(cost)
        precision = 6 if base == SYN else 3
        if round(cost, precision) != round(report["best_cost"], precision):
            raise ValueError(f"Глава {chapter}, этап {stage}. Проверьте J")
        if summary and stage != stages:
            continue
        description = (f"{label}    /    J = {dec(cost, 6)}    /    {integer(calls[-1])} вызовов модели"
                       f"    /    Ошибка = {source.lower()} − модель")
        fig, grid = panel(len(curves), 3, f"Идентификация   ·   этап {stage} из {stages}",
                          description, height=2.78*len(curves)+1.85, legend=legend)
        for axes, (name, t, u, temp, up, tp, ru, rt) in zip(grid, profiles_data):
            compare(axes[0], t, u, up)
            heading(axes[0], name)
            compare(axes[1], t, temp, tp)
            heading(axes[1], f"RMSE температуры   {dec(rt, 4)} °C")
            difference(axes[2], t, u-up)
            heading(axes[2], f"RMSE напряжения   {dec(ru, 4)} В")
            for ax, unit in zip(axes, ["Напряжение, В", "Температура корпуса, °C", "Ошибка, В"]):
                ax.set_ylabel(unit, fontsize=9.5)
        for ax in grid[-1]:
            ax.set_xlabel("Время, мин")
        gallery.save(fig, group, f"Этап {stage} из {stages}  ·  J = {dec(cost, precision)}",
                     f"ch{chapter}_stage{stage}")
    return np.array(costs), np.array(calls)


def convergence(gallery, series_data):
    fig, axes = panel(2, 2, "Ход идентификации полной модели",
                      "Для каждого этапа показан итоговый расчёт по сохранённым параметрам. "
                      "Состав J в двух главах различается.", height=7.6, ratios=[1.35, 1])
    for k, (costs, calls) in enumerate(series_data):
        x = np.arange(1, len(costs)+1)
        ax, bar = axes[:, k]
        color = [BLUE, TEAL][k]
        heading(ax, ["Глава 3   ·   два синтетических профиля",
                     "Глава 4   ·   три стендовых профиля"][k])
        if k:
            ax.set_yscale("log")
            ax.set_ylim(.22, 115)
            marks = [.4, 1, 3, 10, 40]
            ax.set_yticks(marks, ["0,4", "1", "3", "10", "40"])
            ax.minorticks_off()
        else:
            ax.set_ylim(.0042, .0081)
        ax.plot(x, costs, "-o", lw=2, color=color, ms=6)
        for i, v in zip(x, costs):
            ax.annotate(dec(v, 3 if k else 6), (i, v), xytext=(13 if i == 2 else 0, 10),
                        textcoords="offset points", ha="center", size=9, weight="bold")
        ax.set_ylabel("J, логарифмическая шкала" if k else "J")
        heading(bar, f"Вызовы модели за этап   ·   всего {integer(int(calls.sum()))}")
        bar.bar(x, calls, width=.58, color=color)
        bar.set_ylim(0, 1.32*calls.max())
        bar.set_yticks([])
        for i, v in zip(x, calls):
            bar.text(i, v + calls.max()*.055, integer(v), ha="center", size=9)
        for a in (ax, bar):
            a.set_xlim(.4, len(x)+.6)
            a.set_xticks(x)
        bar.set_xlabel("Этап")
    gallery.save(fig, "Обзор", "Идентификация по этапам", "stages")


def load_training(chapter, training=None):
    """Проверка строк, идентификаторов и совпадения с итогами повторного обучения."""
    folder = training if training is not None else DATA / "training" / f"chapter{chapter}"
    meta = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    profiles = meta["profiles"]
    expected = 42 if chapter == 3 else 72
    if len(profiles) != expected or meta["chapter"] != chapter or len(meta["passes"]) != 2:
        raise ValueError(f"Глава {chapter}. Не совпадает состав расчёта")
    history = np.loadtxt(folder / "history.csv", delimiter=";", skiprows=1)
    if (history.ndim != 2 or history.shape[1] != 3 or not np.all(np.isfinite(history))
            or not np.all(np.isin(history[:, 0], [1, 2]))):
        raise ValueError("Неверная история оптимизации")
    for run in (1, 2):
        nums = history[history[:, 0] == run, 1]
        if len(nums) < 2 or not np.array_equal(nums, np.arange(1, len(nums)+1)):
            raise ValueError(f"Неполная последовательность обращений, проход {run}")
    samples = np.loadtxt(folder / "voltages.csv.gz", delimiter=";", skiprows=1)
    if samples.ndim != 2 or samples.shape[1] != 5 or not np.isfinite(samples).all():
        raise ValueError("Некорректные данные напряжений")
    start = 0
    curves = []
    for i, p in enumerate(profiles, 1):
        block = samples[start:start + p["n"]]
        start += p["n"]
        if (p["id"] != i or len(block) != p["n"] or len(block) < 10
                or not np.all(block[:, 0] == i) or not np.all(np.diff(block[:, 1]) > 0)
                or np.min(block[:, 1]) <= 20 or np.min(block[:, 2]) < 1 or np.max(block[:, 2]) > 5):
            raise ValueError(f"Глава {chapter}. Ошибка ряда {i}")
        curves.append((p, block[:, 1:].T))
    target = meta["passes"][-1]["metrics"]
    if start != len(samples) or start != target["n_points"]:
        raise ValueError("Ошибка числа точек")
    metrics = stats(samples[:, 2], samples[:, 3])
    if not np.allclose(metrics, [target[k] for k in ("r2", "rmse", "mae")], rtol=0, atol=1e-10):
        raise ValueError("Нарушена согласованность метрик повторного обучения")
    print(f"Глава {chapter}   {len(curves)} кривых   {len(samples)} точек   "
          f"R² {metrics[0]:.6f}   RMSE {metrics[1]:.6f} В   MAE {metrics[2]:.6f} В")
    return meta["passes"], history, curves, samples


def fit_progress(gallery, chapter, passes, history):
    legend = [("Текущая оценка", BLUE, "-"), ("Лучшее значение", ORANGE, "-")]
    fig, grid = panel(2, 2, f"Настройка RC-модели   ·   глава {chapter}",
                      "Повторное обучение    /    Метод Нелдера — Мида    /    "
                      "Критерий включает взвешенную ошибку и штраф за ограничения.",
                      height=8.2, legend=legend)
    fig.subplots_adjust(bottom=.205, wspace=.27, hspace=.55)
    for i, (ax, best, fit) in enumerate(zip(grid[0], grid[1], passes), 1):
        subset = history[history[:, 0] == i]
        x, y = subset[:, 1], subset[:, 2]
        ax.plot(x, y, color=BLUE, alpha=.72, lw=1.3, marker=".", ms=3)
        if y.min() > 0 and y.max() > 10*y.min():
            ax.set_yscale("log")
            ax.set_ylabel("Критерий, лог. шкала")
        else:
            ax.set_ylabel("Критерий")
        heading(ax, f"Проход {i}   ·   число вычислений {len(y)}")
        best.step(x, np.minimum.accumulate(y), where="post", color=ORANGE, lw=2)
        best.set_xlabel("Номер вычисления критерия")
        best.set_ylabel("Текущий минимум")
        heading(best, f"Лучшее значение   {dec(y.min(), 6)}")
        metrics = fit["metrics"]
        label = f"{integer(metrics['n_points'])} точек    ·    R² = {dec(metrics['r2'], 4)}    ·    RMSE = {dec(metrics['rmse'], 4)} В"
        fig.text(ax.get_position().x0, .085, label, size=10.5, weight="bold", color=TEAL)
        tau = " / ".join(dec(t, 1) for t in fit["tau"])
        fig.text(ax.get_position().x0, .041, f"Постоянные времени, с     {tau}", color=MUTED)
    gallery.save(fig, f"Глава {chapter} · обучение RC", "Оптимизация за два прохода", f"ch{chapter}_fit")


def profile_label(p):
    name = p["file"].removesuffix(".csv")
    name += f"  (№ {p['id']})" if name != f"Dyn{p['id']}" else ""
    return f"{name}   ·   {dec(p['I_mean_A'], 2)} А   ·   {dec(p['T_mean_C'], 0)} °C"


def examples(gallery, chapter, selected):
    fig, grid = panel(3, 2, f"Обучающие разряды   ·   глава {chapter}",
                      "Повторное обучение    /    Расчётные профили    /    "
                      "Начальные состояния RC откалиброваны по первым 60 с.",
                      height=10, legend=[("Полная модель", BLUE, "-"), ("RC-модель", ORANGE, "--")])
    fig.subplots_adjust(hspace=.61, wspace=.24)
    for ax, (p, (t, ref, _, cal)) in zip(grid.flat, selected, strict=True):
        compare(ax, t/60, ref, cal)
        r2, rmse, _ = stats(ref, cal)
        heading(ax, profile_label(p))
        ax.text(1, 1.07, f"R² {dec(r2)}   ·   RMSE {dec(rmse)} В",
                color=TEAL, transform=ax.transAxes, ha="right", va="bottom", size=9.5)
        ax.set_ylabel("Напряжение, В")
    for ax in grid[-1]:
        ax.set_xlabel("Время, мин")
    gallery.save(fig, f"Глава {chapter} · обучение RC", "Шесть обучающих профилей", f"ch{chapter}_examples")


def diagnostics(gallery, chapter, samples):
    n = integer(len(samples))
    fig, grid = panel(2, 2, f"Качество обучения RC-модели   ·   глава {chapter}",
                      f"Повторный расчёт    /    {n} отсчётов    /    "
                      "Верхний ряд — обучение регрессии. Нижний ряд — после калибровки начальных состояний.",
                      height=9.1)
    fig.subplots_adjust(wspace=.24, hspace=.66)
    ref = samples[:, 2]
    low, high = samples[:, 2:].min(), samples[:, 2:].max()
    err_limit = 1000*np.max(np.abs(samples[:, 2:3] - samples[:, 3:]))
    edges = np.linspace(-err_limit, err_limit, 81)
    for k, (scatter, hist) in enumerate(grid):
        pred = samples[:, 3+k]
        r2, rmse, mae = stats(ref, pred)
        e = (ref-pred)*1000
        heading(scatter, f"R² = {dec(r2, 4)}    ·    RMSE {dec(rmse, 4)} В    ·    MAE {dec(mae, 4)} В")
        scatter.scatter(ref, pred, c=BLUE, alpha=.12, s=3, linewidths=0, rasterized=True)
        scatter.plot([low, high], [low, high], color=ORANGE, lw=1.4, ls="--")
        scatter.set_xlabel("Напряжение полной модели, В")
        scatter.set_ylabel("Напряжение RC-модели, В")
        heading(hist, f"Среднее {dec(e.mean(), 1)} мВ    ·    Стандартное отклонение {dec(e.std(), 1)} мВ")
        hist.hist(e, bins=edges, color=TEAL, rwidth=.94)
        hist.set_yscale("log")
        hist.set_ylim(bottom=.8)
        hist.axvline(0, color=ORANGE, lw=1.4, ls="--")
        hist.set_ylabel("Число точек, лог. шкала")
        hist.set_xlabel("Полная модель − RC-модель, мВ")
    gallery.save(fig, f"Глава {chapter} · обучение RC", "Корреляция и распределение ошибок",
                 f"ch{chapter}_errors")


def individual(gallery, chapter, profile):
    p, (t, ref, fitted, cal) = profile
    legend = [("Полная модель", BLUE, "-"), ("Обучение", MUTED, ":"),
              ("После калибровки", ORANGE, "--")]
    name = profile_label(p)
    r2, rmse, mae = stats(ref, cal)
    caption = (f"Глава {chapter}    /    Повторное обучение    /    {integer(len(t))} точек    /    "
               f"После калибровки    R² {dec(r2, 4)}    ·    RMSE {dec(rmse, 4)} В    ·    MAE {dec(mae, 4)} В")
    fig, grid = panel(2, 1, name, caption, height=7.1, legend=legend, ratios=[1.6, 1])
    fig.subplots_adjust(hspace=.44)
    top, bottom = grid[:, 0]
    minutes = t/60
    top.plot(minutes, fitted, color=MUTED, lw=1.65, ls=":")
    compare(top, minutes, ref, cal)
    heading(top, "Напряжение на клеммах, В")
    difference(bottom, minutes, (ref-cal)*1000)
    heading(bottom, "Полная модель − RC-модель после калибровки, мВ")
    bottom.set_xlabel("Время, мин")
    gallery.save(fig, f"Глава {chapter} · отдельные разряды RC", name,
                 f"ch{chapter}_profile{p['id']:02d}")


def cross_validation(gallery):
    with (DATA / "rc/pdf_stage12/training_report.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    x = np.arange(1, len(rows)+1)
    rmse = np.array([float(r["RMSE_LODO_V"]) for r in rows])
    r2 = np.array([float(r["R2_LODO"]) for r in rows])
    fig, axes = panel(2, 1, "Перекрёстная проверка RC-модели   ·   глава 4",
                      "Архивный отчёт    /    72 исключения по одной кривой (LODO)    /    "
                      "Пунктиром отмечено среднее значение.", height=7.7)
    for ax, values, desc, color, worst in [(axes[0, 0], rmse, "RMSE, В", BLUE, np.argmax(rmse)),
                                           (axes[1, 0], r2, "R²", TEAL, np.argmin(r2))]:
        for start in range(0, len(x), 12):
            if start % 24 == 0:
                ax.axvspan(start+.5, start+12.5, color="#edf3f7", zorder=-5)
            ax.text(start+6.5, 1.034, f"{rows[start]['T_mean_C']} °C", ha="center",
                    transform=ax.get_xaxis_transform(), size=10, color=MUTED)
        ax.set_xlim(.5, len(x)+.5)
        ax.set_ylim(min(0, values.min()), values.max() * 1.07)
        ax.bar(x, values, width=.74, color=color)
        ax.bar(x[worst], values[worst], color=ORANGE, width=.74)
        ax.axhline(values.mean(), color=INK, ls="--", lw=1.35)
        ax.set_xticks([1, 6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72])
        ax.set_ylabel(desc)
        extreme = "максимум" if desc.startswith("RMSE") else "минимум"
        ax.text(0, 1.17, f"{desc}   ·   среднее {dec(values.mean(), 4)}   ·   "
                f"{extreme} на Dyn{x[worst]}   ({dec(values[worst], 4)})",
                transform=ax.transAxes, ha="left", va="bottom", weight="bold", size=11)
    fig.subplots_adjust(top=.77, hspace=.65)
    axes[1, 0].set_xlabel("Номер исключённой кривой Dyn")
    gallery.save(fig, "Глава 4 · обучение RC", "LODO для 72 кривых по отчёту", "ch4_lodo")


def controls(gallery):
    legend = [("Полная модель", BLUE, "-"), ("Автономно", ORANGE, "--"), ("EKF", TEAL, ":")]
    fig, axes = panel(2, 2, "Контрольные разряды RC-модели",
                      "Глава 4    /    Версия из PDF    /    Кружки отмечают достижение 2,5 В. "
                      "Время отсечки сравнивается для автономного прогноза.", height=8.2, legend=legend)
    for i, ax in enumerate(axes.flat, 73):
        data = np.loadtxt(DATA / f"rc/pdf_stage12/Dyn{i}.csv", delimiter=";", skiprows=1)
        t, ref, auto, ekf = data[:, [0, 4, 5, 6]].T
        a, b = crossing(ref, 2.5), crossing(auto, 2.5)
        heading(ax, f"Dyn{i}   ·   время до 2,5 В   {dec(a, 1)} и {dec(b, 1)} с   ·   |Δt| {dec(abs(a-b), 1)} с")
        compare(ax, t/60, ref, auto)
        ax.plot(t/60, ekf, lw=1.4, color=TEAL, ls=":")
        ax.axhline(2.5, lw=1, ls="--", color=MUTED)
        ax.scatter([a/60, b/60], [2.5, 2.5], color=[BLUE, ORANGE], s=40, edgecolors="white", zorder=5)
        ax.set_ylabel("Напряжение, В")
        ax.set_xlabel("Время, мин")
    gallery.save(fig, "Глава 4 · контроль", "RC-модель на Dyn73–76", "ch4_control")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "figures", help="Каталог графиков")
    parser.add_argument("--summary", action="store_true", help="Только итоги и обзорные графики")
    parser.add_argument("--training", type=Path, help="Один новый расчёт из export_training.py")
    args = parser.parse_args()
    custom = None
    if args.training:
        custom = json.loads((args.training / "run.json").read_text(encoding="utf-8"))["chapter"]
        if custom not in (3, 4):
            parser.error("Нужна выгрузка для главы 3 или 4")
        if args.out.resolve() == (ROOT / "figures").resolve():
            args.out = ROOT / "output" / "figures"
    check_files()
    gallery = Gallery(args.out)
    runs = [identification(gallery, base, args.summary) for base in (SYN, EXP)]
    convergence(gallery, runs)
    gallery.entries.insert(0, gallery.entries.pop())
    gallery.include(ROOT / "dyn4.png", "Глава 4 · контроль", "Полная модель на Dyn4")
    controls(gallery)
    for chapter in (3, 4):
        passes, history, curves, samples = load_training(chapter, args.training if custom == chapter else None)
        fit_progress(gallery, chapter, passes, history)
        examples(gallery, chapter, curves[::len(curves)//6])
        diagnostics(gallery, chapter, samples)
        gallery.include(DATA / f"training/archive/ch{chapter}_original.png",
                        f"Глава {chapter} · обучение RC", "Архивная сводка для сравнения")
        if chapter == 4:
            cross_validation(gallery)
        if not args.summary:
            for profile in curves:
                individual(gallery, chapter, profile)
    gallery.finish()


if __name__ == "__main__":
    main()
