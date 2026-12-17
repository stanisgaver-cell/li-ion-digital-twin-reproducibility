"""Проверка чисел диссертации по рядам и журналам расчётов. Python 3.10+."""
import csv
import gzip
import hashlib
import json
import math
from bisect import bisect_left
from itertools import groupby
from pathlib import Path
from statistics import fmean, median

from preprocess import LOGS, check_logs
from rc import evaluate

DATA = Path(__file__).resolve().parent / "data"
EXP = DATA / "experimental"
SYN = DATA / "synthetic"


def check_files():
    entries = (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    files = {p.relative_to(DATA).as_posix() for p in DATA.rglob("*")
             if p.is_file() and p.name != "SHA256SUMS"}
    if sorted(files) != sorted(line.split("  ", 1)[1] for line in entries):
        raise ValueError("Состав данных отличается от SHA256SUMS")
    for line in entries:
        digest, name = line.split("  ", 1)
        if hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Неверная сумма SHA-256 для {name}")
    print(f"Проверка SHA-256 пройдена. Файлов — {len(entries)}.")


def series(path):
    result = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=";"):
            point = tuple(float(row[k].replace(",", ".")) for k in ("Time", "Ukl", "TBAkk"))
            if not all(map(math.isfinite, point)) or (result and point[0] <= result[-1][0]):
                raise ValueError(f"{path}, строка {len(result)+2} — данные или порядок времени")
            result.append(point)
    if len(result) < 2:
        raise ValueError(f"Слишком короткий ряд {path}")
    return result


def residuals(observed, modeled):
    """Модель минус наблюдение. Вес каждого отсчёта одинаковый."""
    times = [p[0] for p in modeled]
    out = []
    for t, u, temp in observed:
        if times[0] <= t <= times[-1]:
            j = max(1, bisect_left(times, t))
            t0, u0, temp0 = modeled[j-1]
            t1, u1, temp1 = modeled[j]
            w = (t-t0) / (t1-t0)
            out.append((t, u0+w*(u1-u0)-u, temp0+w*(temp1-temp0)-temp))
    return out


def metrics(errors):
    _, u, temp = zip(*errors)
    return (math.sqrt(fmean(x*x for x in u)), fmean(map(abs, u)), max(map(abs, u)),
            math.sqrt(fmean(x*x for x in temp)), fmean(map(abs, temp)))


def t3(points):
    """Пересечение 3 В. Для незавершённых журналов воспроизводим экстраполяцию."""
    def solve(a, b):
        return a[0] + (3-a[1]) * (b[0]-a[0]) / (b[1]-a[1])

    for a, b in zip(points, points[1:]):
        if a[1] >= 3 >= b[1] and a[1] != b[1]:
            return solve(a, b)
    if 3 < points[-1][1] <= 3.2:
        for j in range(len(points)-1, 0, -1):
            a, b = points[j-1], points[j]
            if math.isclose(a[1], b[1], rel_tol=1e-5, abs_tol=1e-8):
                continue
            if a[1] > b[1]:
                return solve(a, b)
            break
    raise ValueError("Нет пересечения 3 В и подходящего конечного наклона")


def check(label, actual, expected):
    places = len(expected.partition(".")[2])
    if f"{actual:.{places}f}" != expected:
        raise ValueError(f"{label} — получено {actual}, ожидается {expected}")


def stage_metrics(observations, paths, use_time):
    rows = []
    cost = 0.0
    for obs, path in zip(observations, paths, strict=True):
        model = series(path)
        errors = residuals(obs, model)
        ru, au, _, rt, _ = metrics(errors)
        cost += ru**2 + 0.1*rt**2
        if use_time:
            dt = abs(t3(model) - t3(obs))
            cost += (dt/300)**2
            excess, where = max((errors[0][1] - du, t) for t, du, _ in errors if t <= 300)
            rows.append((ru, au, rt, dt, excess, where))
    return cost, rows


def sensitivity(observations, nominal, names):
    """Дополнительная оценка численной устойчивости и подсчёт пар по архивной матрице."""
    extra = DATA / "supplement"
    paths = [extra / f"Dyn{i}_tight.csv" for i in range(1, 4)]
    tight, _ = stage_metrics(observations, paths, True)
    check("Дополнительный расчёт J", tight, "0.406688")
    print(f"Дополнение. При более строгих допусках J = {tight:.9f} "
          f"({(tight/nominal-1):+.2%} относительно штатного расчёта).")
    with (extra / "correlation_matrix.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, delimiter=";")
        labels = next(reader)[1:]
        matrix = {key: list(map(float, cells)) for key, *cells in reader}
    if set(labels) != names or matrix.keys() != names or len(labels) != len(names):
        raise ValueError("Наборы параметров в отчётах и в матрице различаются")
    pairs = 0
    for i, name in enumerate(labels):
        for j in range(i):
            x = matrix[name][j]
            if x != matrix[labels[j]][i] or not abs(x) <= 1:
                raise ValueError("Некорректная корреляционная матрица")
            pairs += abs(x) >= 0.9
    check("Число пар с высокой корреляцией", pairs, "40")
    print(f"В сохранённой матрице для {len(names)} величин пар с |r| ≥ 0.9 — {pairs}.")


def stages(base, targets, n_curves):
    observations = [series(base / "input" / f"Dyn{i}.csv") for i in range(1, n_curves+1)]
    costs, calls = [], []
    names = set()
    print("Этап     J по рядам      J отчёта      J в PDF   Вызовы   Параметры")
    for stage, target in enumerate(targets, 1):
        report_path, = (base / "stages").glob(f"optimization_report_stage{stage}_*.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        calls.append(report["total_evaluations"])
        paths = [base / "model" / f"stage{stage}_Dyn{i}.csv" for i in range(1, n_curves+1)]
        cost, rows = stage_metrics(observations, paths, base == EXP)
        names.update(report["parameters"])
        count = len(report["parameters"])
        print(f"{stage:>4} {cost:>14.9f} {report['best_cost']:>13.9f} {target:>13} {calls[-1]:>8} {count:>10}")
        check(f"Этап {stage}, J по рядам", cost, target)
        check(f"Этап {stage}, J отчёта", report["best_cost"], target)
        if base == SYN:
            check("Число параметров", count, ("27","17","22","56")[stage-1])
            check("Вызовы", calls[-1], ("43901","21915","33744","1728")[stage-1])
        else:
            check("Число параметров", count, "9 6 4 3 2 2 3 6 21".split()[stage-1])
        costs.append(cost)
    print(f"Всего вызовов по журналам — {sum(calls)}")
    if base == SYN:
        check("Вызовы", sum(calls), "101288")
        for i, target in enumerate(("28.8", "10.1", "0.04")):
            check("Снижение J, %", 100*(1-costs[i+1]/costs[i]), target)
    else:
        check("Вызовы", sum(calls), "73908")
        check("Вызовы на этапе 9", calls[-1], "1430")
        penalty = sum((row[3]/300)**2 for row in rows)
        print(f"Этап 9   U и T — {cost-penalty:.6f}   штраф по времени — {penalty:.6f}"
              f" ({penalty/cost:.1%} от J)")
        check("Различных параметров", len(names), "35")
        check("Начальных зарядов", sum(k.startswith("dyn") for k in names), "9")
        sensitivity(observations, cost, names)
    return rows, report


def parameters(report):
    expected = {
        "EbinpD": "1.199805", "EbinnD": "1.995779", "EbinpC": "2.070503",
        "EbinnC": "2.205194", "rLiEpE": "1.477840", "rLiEnE": "1.223337",
        "Rbin0p": "0.016406", "Rm0": "0.006756", "Rbin0n": "0.022410",
        "Rkl": "0.013148", "KBAkk": "0.111721", "CBAkk": "3.423145",
    }
    bounds = {
        "EbinpD": ("0.800", "1.200"), "EbinnD": ("1.200", "2.000"),
        "EbinpC": ("1.400", "2.400"), "EbinnC": ("2.200", "2.400"),
        "rLiEpE": ("1.083", "1.530"), "rLiEnE": ("1.083", "1.230"),
        "Rbin0p": ("0.014667", "0.075000"), "Rm0": ("0.004667", "0.020700"),
        "Rbin0n": ("0.000980", "0.075000"), "Rkl": ("0.000333", "0.033300"),
        "KBAkk": ("0.003000", "0.141750"), "CBAkk": ("2.130000", "8.450000"),
    }
    attr_path, = (EXP / "stages").glob("AccumulatorAttributes_opt_stage9_*.csv")
    with attr_path.open(encoding="utf-8", newline="") as stream:
        attrs = next(csv.DictReader(stream, delimiter=";"))
    for name, value in expected.items():
        check(name, float(attrs[name]), value)
        check(name, report["parameters"][name]["value"], value)
        for bound, target in zip(report["parameters"][name]["bounds"], bounds[name], strict=True):
            check(f"Граница {name}", bound, target)
    print("Таблица 4.3 — совпали 12 оптимальных значений и их границы.")


def training(rows):
    print("\nТаблица 4.4   RMSE U    MAE U   RMSE T    |Δt|, с   спад, В   момент, с")
    targets = [
        "0.035673 0.030356 0.265724 5.656 0.000000",
        "0.142181 0.060970 0.750398 133.322 1.321001",
        "0.110279 0.073093 0.741407 65.246 1.482391",
        "0.096044 0.054806 0.585843 68.075 0.934464",
    ]
    means = [fmean(col) for col in zip(*rows)]
    for i, row in enumerate(rows + [means]):
        label = f"Dyn{i+1}" if i < 3 else "Среднее"
        when = f" {row[5]:10.3f}" if i < 3 else ""
        print(f"{label:<12} {row[0]:.6f} {row[1]:.6f} {row[2]:.6f} {row[3]:9.3f} {row[4]:9.6f}{when}")
        for j, target in enumerate(targets[i].split()):
            if (i, j) == (3, 3):
                check("Среднее |Δt| до округления строк", row[j], "68.074")
                check("Среднее по напечатанным строкам", fmean(round(r[j], 3) for r in rows), target)
            else:
                check(f"Таблица 4.4, {label}, столбец {j+1}", row[j], target)
    print("В PDF 68.075 с по округлённым строкам. Без промежуточного округления",
          f"{means[3]:.6f} с.\nСпад вычислен в первые 300 с.")


def compare_replay(archived, filename, label):
    replay = series(EXP / "model" / filename)
    if [p[0] for p in archived] != [p[0] for p in replay]:
        raise ValueError("Разные временные сетки расчёта Dyn4")
    du, dt = (max(abs(a[k]-b[k]) for a, b in zip(archived, replay)) for k in (1, 2))
    print(f"Dyn4, {label}, max |Δ| к архиву — {du:.3g} В, {dt:.3g} °C")
    if du > 1e-6 or dt > 1e-5:
        raise ValueError("Повтор Dyn4 расходится с архивом")


def validation():
    observed = series(EXP / "input/Dyn4.csv")
    archived = series(EXP / "model/Dyn4_val2.csv")
    with (EXP / "stages/Dyn4_initial.csv").open(newline="", encoding="utf-8") as stream:
        reconstructed = next(csv.DictReader(stream, delimiter=";"))
    with (EXP / "stages/starts_20260504.csv").open(newline="", encoding="utf-8") as stream:
        third = list(csv.DictReader(stream, delimiter=";"))[2]
    if reconstructed.keys() != third.keys() or any(
        not math.isclose(float(v), float(third[k]), abs_tol=1e-12, rel_tol=0)
        for k, v in reconstructed.items()
    ):
        raise ValueError("Старт Dyn4 отличается от третьей строки файла начальных состояний")
    print("\nСовпадают все пять компонент старта Dyn4 в пределах 10⁻¹².")
    compare_replay(archived, "Dyn4_recalculated.csv", "старт восстановлен из архива")
    compare_replay(archived, "Dyn4_from_Dyn3_start.csv", "старт из строки 3 от 04.05.2026")
    print("Таблица 4.5    N      RMSE U    MAE U    max U    RMSE T   MAE T")
    errors = residuals(observed, archived)
    for start, targets in [(0, "0.113 0.073 0.950 1.242 1.110"),
                           (1500, "0.037 0.035 0.058 0.897 0.828")]:
        subset = [p for p in errors if p[0] >= start]
        values = metrics(subset)
        print(f"от {start//60:2} мин {len(subset):6}    ", "  ".join(f"{x:.5f}" for x in values))
        for value, expected in zip(values, targets.split(), strict=True):
            check(f"Таблица 4.5, от {start} с", value, expected)
    ru, _, _, rt, _ = metrics(errors)
    u = [p[1] for p in observed]
    accuracy = 100*(1-ru/(max(u)-min(u)))
    jval = ru**2 + 0.1*rt**2
    print(f"Формулы (4.2) и (4.3)   A_U = {accuracy:.4f} %   J_val = {jval:.6f}")
    start = sum(e[1]**2 for e in errors if e[0] <= 300)
    print(f"Доля суммы квадратов ошибок U за первые 300 с — {start/sum(e[1]**2 for e in errors):.1%}")
    check("A_U, %", accuracy, "90.1")
    check("J_val", jval, "0.167")
    return max(u)-min(u)


def rc_report(folder):
    """Коэффициенты в порядке признаков модели. Пропущенные в (4.4) члены округляются до нуля."""
    model = json.loads((folder / "coefficients.json").read_text(encoding="utf-8"))
    check("Свободный член (4.4)", model["intercept"], "36.117802")
    targets = """
        -5.617062 25.524335 -9.266186 3.597158 -0.177402 -0.660614 0.006905 -12.110544
        -59.455652 -17.529838 -0.089258 0.396721 0.567103 0.158789 8.099821 3.220889
        -0.067488 0.078139 0.002194 -0.023707 -0.035710 0.000000 0.004193 0.000414
        0.000000 0.000000 1.345322 0.378611 -0.000002 0.086181 -0.208798 -0.013439
    """.split()
    for name, value, target in zip(model["feature_names"], model["coef"], targets, strict=True):
        check(f"(4.4) {name}", abs(value) if target == "0.000000" else value, target)
    print("Формула (4.4) — коэффициенты совпали до шести десятичных знаков.")

    summary = json.loads((folder / "training_summary.json").read_text(encoding="utf-8"))
    with (folder / "training_report.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream, delimiter=";"))
    if [r["file"] for r in rows] != [f"Dyn{i}.csv" for i in range(1, 73)]:
        raise ValueError("Ожидались данные отчёта для Dyn1–72")
    n = sum(int(r["n_points"]) for r in rows)
    check("Отсчёты по 72 строкам", n, "348020")
    train = summary["metrics"]
    for key, target in [("n_points", "348020"), ("n_dynamics", "72"),
                        ("r2", "0.9849"), ("rmse", "0.0544"), ("mae", "0.0277")]:
        check(f"Обучение, отчёт, {key}", train[key], target)
    print(f"Таблица 4.6, обучение по отчёту   {n} отсчётов   R² {train['r2']:.4f}   "
          f"RMSE {train['rmse']:.4f} В   MAE {train['mae']:.4f} В")
    for field, avg, mid in [("R2_LODO", "0.9425", "0.9753"), ("RMSE_LODO_V", "0.0611", "0.0531")]:
        vals = [float(r[field]) for r in rows]
        check(field, fmean(vals), avg)
        check(field, median(vals), mid)
        print(f"{field} по 72 строкам отчёта   среднее {fmean(vals):.4f}   медиана {median(vals):.4f}")


def rc_controls(span):
    print("\nДве расчётные серии RC. Только первая соответствует цифрам таблицы 4.6.")
    root = DATA / "rc"
    original, = root.glob("AccumulatorAttributes_opt_stage12_*.csv")
    if original.read_bytes() != (root / "pdf_stage12/AccumulatorAttributes.csv").read_bytes():
        raise ValueError("Параметры генератора отличаются от этапа 12")

    def attributes(path):
        with path.open(encoding="utf-8", newline="") as stream:
            row = next(csv.DictReader(stream, delimiter=";"))
            return {k: float(v.replace(",", ".")) for k, v in row.items()}

    reference, = (EXP / "stages").glob("AccumulatorAttributes_opt_stage9_*.csv")
    ninth = attributes(reference)
    twelfth = attributes(original)
    other = attributes(root / "alternative_stage9/AccumulatorAttributes.csv")
    if not ninth.keys() == twelfth.keys() == other.keys():
        raise ValueError("Разные наборы атрибутов генератора")

    def differences(values):
        return sum(not math.isclose(ninth[k], values[k], rel_tol=1e-12, abs_tol=1e-14)
                   for k in ninth)

    print(f"Этапы 9 и 12 — различий {differences(twelfth)} из {len(ninth)} атрибутов.")
    if differences(other) or not differences(twelfth):
        raise ValueError("Не подтверждена связь вариантов RC с параметрами этапов")
    rc_report(root / "pdf_stage12")
    for folder, expected in [
        ("pdf_stage12", "0.9813 0.0527 0.0214 23.6 1.0000 0.0018 0.0006 0.1"),
        ("alternative_stage9", "0.9839 0.0389 0.0297 93.0 1.0000 0.0012 0.0005 0.3"),
    ]:
        values = evaluate(root / folder)
        for value, target in zip(values, expected.split(), strict=True):
            check(folder, value, target)
        if folder == "pdf_stage12":
            # В иллюстрации (4.5) используются округлённые RMSE и среднее |Δt|.
            du = (round(values[1], 3)/span)**2
            dt = (round(values[3], 1)/300)**2
            check("Вклад U × 1000", 1000*du, "2.2")
            check("Вклад времени × 1000", 1000*dt, "6.2")
            print(f"Пример (4.5)   вклад U {du:.6f}   вклад времени {dt:.6f}")


def training_voltages(chapter):
    """По отсчётам нового прогона проверяем сводку и, в главе 4, архивные строки."""
    root = DATA / "training" / f"chapter{chapter}"
    run = json.loads((root / "run.json").read_text(encoding="ascii"))
    expected = run["passes"][-1]["metrics"]
    if chapter == 4:
        pdf = DATA / "rc/pdf_stage12"
        with (pdf / "training_report.csv").open(newline="", encoding="utf-8") as file:
            report = list(csv.DictReader(file, delimiter=";"))
        with (pdf / "coefficients.json").open(encoding="utf-8") as file:
            coeff = json.load(file)
        fitted = run["passes"][-1]
        for key in ("coef", "tau", "intercept"):
            a, b = fitted[key], coeff[key]
            pairs = [(a, b)] if key == "intercept" else zip(a, b, strict=True)
            if any(abs(x-y) > 1e-8 for x, y in pairs):
                raise ValueError(f"Глава 4. Расхождение с архивом по {key}")

    def score(y, errors):
        mean = fmean(y)
        mse = fmean(e*e for e in errors)
        return (1-mse/fmean((v-mean)**2 for v in y), math.sqrt(mse), fmean(map(abs, errors)))

    y, fit, cal = [], [], []
    with gzip.open(root / "voltages.csv.gz", "rt", encoding="ascii", newline="") as stream:
        reader = csv.reader(stream, delimiter=";")
        if next(reader) != ["id", "Time_s", "U_ref_V", "U_fit_V", "U_cal_V"]:
            raise ValueError("Неверные столбцы напряжений")
        groups = groupby(reader, key=lambda row: int(row[0]))
        for p, (ident, rows) in zip(run["profiles"], groups, strict=True):
            start = len(y)
            last = 20
            for _, t, ref, raw, adjusted in rows:
                u = float(ref)
                if int(t) <= last or not 1 <= u <= 5:
                    raise ValueError(f"Неверное время или напряжение в профиле {ident}")
                last = int(t)
                y.append(u)
                fit.append(u-float(raw))
                cal.append(u-float(adjusted))
            if ident != p["id"] or len(y)-start != p["n"]:
                raise ValueError(f"Несогласованные данные ряда {ident}")
            if chapter == 4:
                row = report[ident-1]
                if p["file"] != row["file"] or p["n"] != int(row["n_points"]):
                    raise ValueError(f"Расхождение с отчётом по ряду {ident}")
                fields = ("R2_calibrated", "RMSE_calibrated_V", "MAE_calibrated_V")
                for k, value in zip(fields, score(y[start:], cal[start:]), strict=True):
                    check(f"Ряд {ident}, {k}", value, row[k])
    check("Число кривых", len(run["profiles"]), "42" if chapter == 3 else "72")
    check("Число отсчётов", len(y), str(expected["n_points"]))
    r2, rmse, mae = score(y, fit)
    for k, v in zip(("r2", "rmse", "mae"), (r2, rmse, mae), strict=True):
        if not math.isclose(v, expected[k], rel_tol=0, abs_tol=1e-10):
            raise ValueError(f"Расхождение с повторным обучением главы {chapter}, {k}")
    a, b, c = score(y, cal)
    print(f"Глава {chapter}, повторное обучение   {len(y)} точек   R² {r2:.4f}   RMSE {rmse:.4f} В   MAE {mae:.4f} В")
    print(f"После калибровки начальных состояний   R² {a:.4f}   RMSE {b:.4f} В   MAE {c:.4f} В")
    if chapter == 4:
        for k, v in zip(["0.9849", "0.0544", "0.0277"], (r2, rmse, mae), strict=True):
            check("Таблица 4.6, обучение", v, k)
        print("Совпали параметры RC и три метрики каждой из 72 кривых в точности архивного отчёта.")
    else:
        print("В PDF для главы 3 указаны 256208 точек и RMSE 0.1097 В. Повторный расчёт отличается.")


def main():
    check_files()
    check_logs()
    print("\nТаблица 3.4 · синтетические данные")
    stages(SYN, "0.007354 0.005237 0.004710 0.004708".split(), 2)
    print("\nТаблица 4.1 · опыт. Последнее U в журнале и после обработки.\nТолько для оценки t(3 В) у Dyn1–3 продолжен конечный участок. Доля дана от t(3 В).")
    for i, (rate, ambient) in enumerate([("1.0","26.5"),("1.0","5.0"),("0.7","11.4"),("1.0","6.5")], 1):
        path = EXP / "input" / f"Dyn{i}.csv"
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream, delimiter=";"):
                check("Ток", float(row["Icur"]), rate)
                check("Температура среды", float(row["Tokr"]), ambient)
        points = series(path)
        raw = series(EXP / "logs" / LOGS[i-1])
        if points[0][0] != 0 or [p[0] for p in points] != [p[0] for p in raw]:
            raise ValueError(f"Dyn{i} — проверьте временные отметки журнала и обработанного ряда")
        end, u, _ = points[-1]
        print(f"Dyn{i}   {rate} C   {ambient:>4} °C   запись {end:.3f} с   "
              f"журнал {raw[-1][1]:.2f} В   после обработки {u:.3f} В")
        if i <= 3:
            cutoff = t3(points)
            extra = cutoff - end
            print(f"       t(3 В) {cutoff:.3f} с   за пределами записи {extra:.3f} с "
                  f"({extra/cutoff:.2%})")
        else:
            print("       Контрольный разряд. Время отсечки в J_val не входит.")
    print("\nТаблица 4.2 · экспериментальные данные")
    rows, report = stages(EXP, "37.112 1.064 0.755 0.658 0.486 0.455 0.450 0.400 0.397".split(), 3)
    parameters(report)
    training(rows)
    span = validation()
    rc_controls(span)
    print("\nЧисленные данные графиков обучения RC")
    for chapter in (3, 4):
        training_voltages(chapter)
    print("\nСверка завершена. Учтена разница округления в таблице 4.4.")


if __name__ == "__main__":
    main()
