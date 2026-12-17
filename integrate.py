"""Дополнительная интеграция по параметрам главы 4. Требуется исходная модель."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import SystemDescription as model
from MathProtEnergyProc import NonEqSystemQ, NonEqSystemQDyn
from MathProtEnergyProc.IntegrateDyn import standartIntegrateDyn

from verify import DATA, EXP, check, check_files, series, metrics, residuals, t3

STAGES = EXP / "stages"
N_INPUT = len(model.UParametersSystemParametersNames)


def numeric_csv(path, precision=None):
    frame = pd.read_csv(path, sep=";", float_precision=precision)
    for key in frame.select_dtypes(include="object"):
        frame[key] = frame[key].str.replace(",", ".", regex=False).astype(float)
    return frame


def drive(t, parameters):
    """Токовый режим для одного шага решателя."""
    current = model.fU(np.array([t], dtype=float), parameters[:N_INPUT])
    return np.hstack((current, parameters[N_INPUT:]))


def observe(t, coordinates, temperatures, parameters):
    current = model.fU(t, parameters[:N_INPUT])
    return model.CharacteristicsFunction(t, coordinates, temperatures, current, parameters[N_INPUT:])


def solve(stage, modes, starts, rtol=1e-3, atol=1e-6, precision=None):
    attrs_file, = STAGES.glob(f"AccumulatorAttributes_opt_stage{stage}_*.csv")
    n = len(modes)
    attrs = pd.concat([numeric_csv(attrs_file, precision)] * n, ignore_index=True)
    settings = pd.concat([numeric_csv(STAGES / "IntegrateAttributes.csv")] * n, ignore_index=True)
    frame = pd.concat([modes, starts, attrs], axis=1)
    frame, durations, grids = model.InputArrayCreate(frame, settings)
    parameters = frame[model.UParametersSystemParametersNames + model.otherSystemParametersNames].to_numpy()
    states = frame[model.stateCoordinatesNames].to_numpy()
    temperatures = frame[model.reducedTemperaturesEnergyPowersNames].to_numpy()
    system = NonEqSystemQ(*model.StructureFunction())
    model.ConstParametersFunction(system)
    integrator = standartIntegrateDyn(method="LSODA", rtol=rtol, atol=atol)
    solver = NonEqSystemQDyn(system, drive, observe, integrator)
    for i in range(n):
        outputs = solver.NonEqSystemDynamicQ(
            durations[i], states[i], temperatures[i], parameters[i], t_eval=grids[i])
        result = np.column_stack([outputs[k].ravel() for k in (0, 1, 6)])  # Time, Ukl, TBAkk
        if not np.isfinite(result).all() or not np.array_equal(result[:, 0], grids[i]):
            raise ValueError(f"Неполный расчёт Dyn{i+1}")
        yield result


def compare(values, path):
    ref = np.asarray(series(path))
    if ref.shape != values.shape or not np.allclose(ref[:, 0], values[:, 0], rtol=0, atol=1e-10):
        raise ValueError(f"Изменилась сетка времени для {path.name}")
    return np.max(np.abs(values[:, 1:] - ref[:, 1:]), axis=0)


def main():
    check_files()
    manifest = Path(__file__).with_name("model_sources.sha256")
    for line in manifest.read_text(encoding="ascii").splitlines():
        expected, filename = line.split("  ", 1)
        content = Path(model.__file__).with_name(filename).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Другая версия SystemDescription, файл {filename}")
    print("Версия SystemDescription совпадает по восьми исходным файлам.")
    modes = numeric_csv(STAGES / "ModesAttributes.csv")
    obs = [series(EXP / "input" / f"Dyn{i}.csv") for i in range(1, 4)]
    targets = "37.112 1.064 0.755 0.658 0.486 0.455 0.450 0.400 0.397".split()
    runs = [(stage, target, 1e-3, 1e-6) for stage, target in enumerate(targets, 1)]
    runs.append((9, "0.406688", 1e-8, 1e-11))
    for stage, target, rtol, atol in runs:
        begin_file, = STAGES.glob(f"AccumulatorBeginState_opt_stage{stage}_*.csv")
        starts = numeric_csv(begin_file).rename(columns=lambda key: key.removesuffix("0"))
        differences = []
        cost = 0.0
        for i, values in enumerate(solve(stage, modes, starts, rtol, atol), 1):
            ref = (EXP / "model" / f"stage{stage}_Dyn{i}.csv" if rtol == 1e-3 else
                   DATA / "supplement" / f"Dyn{i}_tight.csv")
            differences.append(compare(values, ref))
            ru, _, _, rt, _ = metrics(residuals(obs[i-1], values))
            cost += ru**2 + 0.1*rt**2 + ((t3(obs[i-1])-t3(values))/300)**2
        du, dt = np.max(differences, axis=0)
        print(f"Этап {stage}   rtol {rtol:g}   J {cost:.9f}   max |Δ| к выгрузке {du:.3g} В, {dt:.3g} °C")
        if du > 1e-6 or dt > 1e-5:
            raise ValueError(f"Этап {stage} расходится с контрольными кривыми")
        check(f"Этап {stage}, J", cost, target)

    control = modes.iloc[:1].copy()
    control.loc[0, "Tokr"] = 6.483
    for name in ("Dyn4_initial.csv", "starts_20260504.csv"):
        start = numeric_csv(STAGES / name, "round_trip").tail(1).reset_index(drop=True)
        values, = solve(9, control, start, precision="round_trip")
        du, dt = compare(values, EXP / "model/Dyn4_val2.csv")
        print(f"Dyn4   {name}   max |Δ| к архиву {du:.3g} В, {dt:.3g} °C")
        if du > 1e-6 or dt > 1e-5:
            raise ValueError("Повтор Dyn4 расходится с архивом")


if __name__ == "__main__":
    main()
