"""Дополнительный экспорт при наличии исходной программы RC и каталога step_1."""
import argparse
import csv
import gzip
import json
from pathlib import Path
import sys
import tempfile

import numpy as np


def train(source, scratch):
    """Фиксируем реальные обращения к целевой функции, не меняя их результат."""
    sys.path.insert(0, str(source))
    from rc_model import RCPipeline, RCConfig, model as mod

    cfg = RCConfig(data_dir=source / "step_1", output_dir=scratch)
    pipeline = RCPipeline(cfg)
    dynamics = pipeline._load_all([source / "step_1"])
    model = pipeline.model
    minimize = mod.minimize
    fit_one = model._fit_one_pass
    history, passes = [], []

    def watch(func, *args, **kwargs):
        if kwargs.get("method") != "Nelder-Mead":
            return minimize(func, *args, **kwargs)
        calls = []
        history.append(calls)

        def trace(x):
            value = func(x)
            calls.append(float(value))
            return value

        return minimize(trace, *args, **kwargs)

    def observe(ds):
        result = fit_one(ds)
        passes.append(dict(metrics=model.metrics, coef=model.coef.tolist(),
                           intercept=float(model.intercept), tau=model.tau.tolist(), Ea=float(model.Ea)))
        print("Проход", len(passes), "оценок", len(history[-1]), "RMSE, В", model.metrics["rmse"])
        return result

    mod.minimize = watch
    model._fit_one_pass = observe
    try:
        model.fit(dynamics)
    finally:
        mod.minimize = minimize
        model._fit_one_pass = fit_one
    (scratch / "passes.json").write_text(json.dumps(passes, default=float), encoding="utf-8")
    (scratch / "history.json").write_text(json.dumps(history), encoding="utf-8")
    for d in dynamics:
        t, u = d["t"], d["Ukl"]
        mask = ((t > cfg.transient_duration) & (u >= cfg.Ukl_train_min)
                & (u <= cfg.Ukl_max) & (d["SOC"] > cfg.SOC_min))
        x, y, _ = model._build_features_single(d, model.tau, model.Ea)
        if not np.array_equal(u[mask], y):
            raise ValueError(f"Маска не соответствует матрице признаков {d['file']}")
        np.savez(scratch / Path(d["file"]).stem, t=t[mask], Uref=y, Ufit=model._predict_from_X(x),
                 Ucal=model.predict_dynamic(d)[mask], I=d["I_mean"], Ta=d["T_mean"])


def export(scratch, dest, chapter):
    """Кривые и параметры двух проходов. Номер графика и номер Dyn могут различаться."""
    sources = sorted(scratch.glob("Dyn*.npz"), key=lambda p: int(p.stem[3:]))
    history = json.loads((scratch / "history.json").read_text(encoding="utf-8"))
    passes = json.loads((scratch / "passes.json").read_text(encoding="utf-8"))
    if len(history) != 2 or len(passes) != 2 or len(sources) != {3: 42, 4: 72}[chapter]:
        raise ValueError("Неполный набор кривых или проходов обучения")
    dest.mkdir(parents=True, exist_ok=True)
    metadata = {"chapter": chapter, "passes": passes, "profiles": []}
    with (dest / "history.csv").open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f, delimiter=";", lineterminator="\n")
        writer.writerow(["pass", "evaluation", "objective"])
        for i, calls in enumerate(history, 1):
            writer.writerows((i, j, x) for j, x in enumerate(calls, 1))
    with gzip.GzipFile(dest / "voltages.csv.gz", "wb", compresslevel=6, mtime=0) as f:
        f.write(b"id;Time_s;U_ref_V;U_fit_V;U_cal_V\n")
        for i, path in enumerate(sources, 1):
            with np.load(path, allow_pickle=False) as ds:
                t = ds["t"]
                metadata["profiles"].append(dict(id=i, file=path.stem + ".csv", n=len(t),
                                                 I_mean_A=float(ds["I"]), T_mean_C=float(ds["Ta"])))
                data = np.column_stack([np.full_like(t, i), t, ds["Uref"], ds["Ufit"], ds["Ucal"]])
                np.savetxt(f, data, fmt="%d;%d;%.12f;%.12f;%.12f")
    (dest / "run.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chapter", type=int, choices=[3, 4])
    parser.add_argument("source", type=Path, help="Доверенный каталог с rc_model/ и step_1/")
    parser.add_argument("--out", type=Path, default=Path("output"))
    args = parser.parse_args()
    source = args.source.resolve()
    if not (source / "rc_model/model.py").is_file() or not (source / "step_1").is_dir():
        parser.error("Нужны исходники rc_model и обучающие ряды step_1")
    with tempfile.TemporaryDirectory() as work:
        train(source, Path(work))
        export(Path(work), args.out / f"chapter{args.chapter}", args.chapter)
