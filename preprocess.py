"""Восстановление входных рядов из журналов стенда, раздел 4.1.1."""
import csv
import io
import math
import operator
import statistics
from pathlib import Path

EXPERIMENT = Path(__file__).resolve().parent / "data" / "experimental"
LOGS = (
    "battery4_20260409_171852.csv",
    "battery4_20260410_153959_154341_merged.csv",
    "battery4_20260421_145507.csv",
    "battery4_20260430_132121(4).csv",
)


def smooth(xs, sigma):
    """Симметричное гауссово ядро. Границы отражены без повторения края."""
    r = 4 * sigma
    weights = [math.exp(-0.5 * (i / sigma)**2) for i in range(-r, r+1)]
    scale = math.fsum(weights)
    padded = xs[r:0:-1] + xs + xs[-2:-r-2:-1]
    return [sum(map(operator.mul, weights, padded[i:i+len(weights)])) / scale
            for i in range(len(xs))]


def clean_tail(u):
    values = u.copy()
    for i in range(int(0.85 * len(u)), len(u)):
        window = values[i-5:i+6]
        center = statistics.median(window)
        mad = statistics.median(abs(x-center) for x in window)
        if abs(values[i]-center) > max(0.015, 3 * 1.4826 * mad):
            values[i] = center
    return values


def rebuild(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, delimiter=";")
        rows = list(reader)
    current = round(statistics.median(float(r["Icur"]) for r in rows) / 3.0, 1)
    ambient = statistics.fmean(float(r["Tokr"]) for r in rows if r["Tokr"].strip())
    case = smooth([float(r["TBAkk"]) for r in rows], 320)
    u = [float(r["Ukl"]) for r in rows]
    filtered = smooth(clean_tail(u), 14)
    anchor = u[0] - filtered[0]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, reader.fieldnames, delimiter=";", lineterminator="\r\n")
    writer.writeheader()
    for row, temp, volts in zip(rows, case, filtered, strict=True):
        voltage = volts + anchor * math.exp(-float(row["Time"]) / 0.7)
        writer.writerow(dict(row, Icur=f"{current:.3f}", Tokr=f"{ambient:.3f}",
                             TBAkk=f"{temp:.3f}", Ukl=f"{voltage:.3f}"))
    return output.getvalue().encode("utf-8")


def check_logs():
    for i, name in enumerate(LOGS, 1):
        content = rebuild(EXPERIMENT / "logs" / name)
        expected = (EXPERIMENT / "input" / f"Dyn{i}.csv").read_bytes()
        if content != expected:
            raise ValueError(f"Dyn{i} — расхождение при восстановлении из {name}")
        print(f"Dyn{i}   {len(content.splitlines())-1:>5} строк   {name}   совпадает побайтно")


if __name__ == "__main__":
    check_logs()
