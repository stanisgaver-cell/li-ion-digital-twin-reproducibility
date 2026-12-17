"""Проверка двух контрольных расчётов RC по коэффициентам и стартовым состояниям."""
import csv
import json
from math import asinh, exp, fsum, log, sqrt
from statistics import fmean


def voltage(state, current, temp, ambient, arr, coef, intercept):
    """Базис из coefficients.json. Производные температуры в двух расчётах отключены."""
    s = min(0.999, max(0.001, state[0]))
    dt = temp - ambient
    i = current
    values = [
        s, s*s, s**3, sqrt(s), log(s), log(1-s), (1-s)**(-0.7), s*log(s),
        arr, arr*s, arr*log(s), arr*log(1-s), temp, temp*s, arr**2, arr**2*s,
        i, i*arr, i*s, *state[1:], dt, i*dt, 0, 0,
        exp(-10*s), exp(-20*s), 1/s**2, asinh(i), asinh(i)*arr, i*exp(-10*s),
    ]
    return intercept + fsum(c*x for c, x in zip(coef, values, strict=True))


def predict(rows, initial, model):
    """Шаг 1 с. EKF выдаёт прогноз до поступления напряжения текущего шага."""
    cfg = model["config"]
    coef = model["coef"]
    decay = [1.0] + [exp(-1/tau) for tau in model["tau"]]
    autonomous = initial.copy()
    tracking = initial.copy()
    indices = range(4)
    cov = [[0.10**2 if j == k else 0. for k in indices] for j in indices]
    last_i = rows[0][1]
    for n, (t, i, temp, ambient, observed, _, _) in enumerate(rows):
        if t != n:
            raise ValueError(f"Ожидался шаг 1 с, строка {n+2}")
        arr = exp(-cfg["Ea_opt"]/8.617e-5 * (1/(temp+273.15) - 1/(cfg["T_ref_C"]+273.15)))

        def output(x):
            return voltage(x, i, temp, ambient, arr, coef, model["intercept"])

        # На первом отсчёте автономной ветви добавляем отклик на ток к старту.
        for state in (autonomous, tracking):
            first = n == 0 and state is autonomous
            if not first:
                state[0] = max(0.0001, state[0]-abs(i)/cfg["C_nom"])
            for j in (1, 2, 3):
                state[j] = (1 if first else decay[j])*state[j] + i*arr*(1-decay[j])
        before_update = output(tracking)
        yield output(autonomous), before_update

        # F диагональна. H содержит численную производную по SoC и три коэффициента RC.
        boost = 4 if abs(i-last_i) > 0.3 else 1
        last_i = i
        q = [0.002**2] + [boost*0.025**2]*3
        for j in indices:
            for k in indices:
                cov[j][k] *= decay[j]*decay[k]
            cov[j][j] += q[j]
        s = min(0.9999, tracking[0])
        lo, hi = max(0.0001, s-0.002), min(0.9999, s+0.002)
        slope = (output([hi]+tracking[1:])-output([lo]+tracking[1:]))/(hi-lo)
        h = [slope] + coef[19:22]
        ph = [fsum(row[k]*h[k] for k in indices) for row in cov]
        variance = 0.020**2 + fsum(ph[j]*h[j] for j in indices)
        for j in indices:
            gain = ph[j]/variance
            tracking[j] += gain*(observed-before_update)
            for k in indices:
                cov[j][k] -= gain*ph[k]
        tracking[0] = min(1., max(0.0001, tracking[0]))


def crossing(u, threshold):
    for n, (a, b) in enumerate(zip(u, u[1:])):
        if a >= threshold > b:
            return n + (a-threshold)/(a-b)
    raise ValueError(f"Нет пересечения {threshold} В")


def evaluate(folder):
    model = json.loads((folder / "coefficients.json").read_text(encoding="utf-8"))
    threshold = model["config"]["Ukl_target"]
    starts = [json.loads(s) for s in (folder / "startup.jsonl").read_text().splitlines()]
    if [row["file"] for row in starts] != [f"Dyn{i}.csv" for i in range(73, 77)]:
        raise ValueError("Ожидались начальные состояния Dyn73–76")
    points = []
    deviations = [[], []]
    max_diff = 0
    for start in starts:
        with (folder / start["file"]).open(encoding="utf-8", newline="") as stream:
            reader = csv.reader(stream, delimiter=";")
            next(reader)
            rows = [tuple(map(float, r)) for r in reader]
        real = [r[4] for r in rows]
        baseline = crossing(real, threshold)
        estimates = list(predict(rows, start["state"], model))
        for row, pair in zip(rows, estimates, strict=True):
            max_diff = max(max_diff, abs(row[5]-pair[0]), abs(row[6]-pair[1]))
            if row[0] > 60 and 1 <= row[4] <= 5:
                points.append((row[4], *pair))
        for j in (0, 1):
            t = crossing([p[j] for p in estimates], threshold)
            deviations[j].append(abs(t-baseline))
    print(f"\n{folder.name}   {threshold} В   {len(points)} точек   max |ΔU| к программе {max_diff:.2e} В")
    if max_diff > 1e-6:
        raise ValueError("Пересчёт RC отличается от программы более чем на 1 мкВ")
    mean = fmean(p[0] for p in points)
    variance = fmean((p[0]-mean)**2 for p in points)
    metrics = []
    for j, name in enumerate(("Автономно", "EKF")):
        errors = [p[j+1]-p[0] for p in points]
        mse = fmean(e*e for e in errors)
        values = (1-mse/variance, sqrt(mse), fmean(map(abs, errors)), fmean(deviations[j]))
        print(f"{name:<10} R² {values[0]:.4f}   RMSE {values[1]:.4f} В   MAE {values[2]:.4f} В   "
              f"среднее |Δt| {values[3]:.1f} с")
        metrics.extend(values)
    return metrics
