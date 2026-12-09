"""Busca qué características de la señal separan las operaciones buenas de las malas.
Los umbrales (terciles) se fijan SOLO con 2024; después se miran 2025 y 2026 sin tocar nada."""
import sys, os, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from motor import *
m1 = cargar("EURUSD")
def sub(a, b):
    ta = dt.datetime.strptime(a, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp()
    tb = dt.datetime.strptime(b, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp()
    i = (m1["t"] >= ta) & (m1["t"] < tb); return {k: v[i] for k, v in m1.items()}
per = {"2024": sub("2024-01-01", "2025-01-01"), "2025": sub("2025-01-01", "2026-01-01"), "2026": sub("2026-01-01", "2026-07-02")}
tf, obj, coste = int(sys.argv[1]), sys.argv[2], float(sys.argv[3])
T = {k: backtest(d, Cfg(tf=tf, objetivo=obj, coste=coste, min_rr=0)) for k, d in per.items()}
feats = [k for k in T["2024"][0] if k.startswith("f_")]
print(f"M{tf} {obj} coste {coste*1e4:.1f} pips  | n por año:", {k: len(v) for k, v in T.items()})
print(f"{'característica':<18}{'tramo (umbral 2024)':<26}" + "".join(f"{k:>16}" for k in per))
hallazgos = []
for f in feats:
    ref = np.array([x[f] for x in T["2024"]])
    q = np.quantile(ref, [1/3, 2/3]) if f not in ("f_sesion", "f_dow") else None
    tramos = []
    if f == "f_sesion": tramos = [("Londres", lambda v: v == 0), ("Nueva York", lambda v: v == 1)]
    elif f == "f_dow": tramos = [(n, (lambda d: lambda v: v == d)(i)) for i, n in enumerate(["lun", "mar", "mié", "jue", "vie"])]
    else:
        esc = 1e4 if f in ("f_stop", "f_hueco", "f_profund", "f_cuerpo", "f_rango") else 1
        u = "p" if esc == 1e4 else ""
        tramos = [(f"bajo (<{q[0]*esc:.1f}{u})", lambda v: v < q[0]), (f"medio", lambda v: (v >= q[0]) & (v < q[1])), (f"alto (>={q[1]*esc:.1f}{u})", lambda v: v >= q[1])]
    for nom, cond in tramos:
        fila = []; rs = {}
        for k, tr in T.items():
            sel = [x["R"] for x in tr if cond(x[f])]
            rs[k] = (np.mean(sel) if sel else 0, len(sel)); fila.append(f"{rs[k][0]:+.2f} (n={rs[k][1]})".rjust(16))
        print(f"{f[2:]:<18}{nom:<26}" + "".join(fila))
        if rs["2024"][0] > 0.05 and rs["2025"][0] > 0.05 and rs["2026"][0] > 0.05 and min(n for _, n in rs.values()) >= 30:
            hallazgos.append((f, nom))
print("\nTramos positivos (> +0.05 R) en los TRES años con al menos 30 operaciones por año:", hallazgos or "ninguno")
