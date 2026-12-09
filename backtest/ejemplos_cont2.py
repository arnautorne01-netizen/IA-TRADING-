"""Gráficos de la continuación simple. Uso: python3 -I ejemplos_cont2.py <pkl> <carpeta>"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motor import cargar, remuestrear, _MAD
import numpy as np, pandas as pd, datetime as dt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.patches import Rectangle
df = pd.read_pickle(sys.argv[1]); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
m1 = cargar("EURUSD"); m = remuestrear(m1, 1)
d = df[(df.tf == 1) & (df.zona.isin(["M5", "M15", "M30"]))]
rng = np.random.default_rng(11); el = []
for w in (1, 1, 1, 0, 0, 0):
    c = d[(d["w2.0"] == w) & ~d.index.isin(el)]; el.append(int(rng.choice(c.index)))
dd = lambda t: md.date2num(dt.datetime.fromtimestamp(int(t), _MAD).replace(tzinfo=None))
for n, ix in enumerate(el, 1):
    r = d.loc[ix]; t0, t1 = r.x_kb - 1800, r["s2.0"] + 900
    a, b = np.searchsorted(m["t"], [t0, t1])
    fig, ax = plt.subplots(figsize=(13, 6.5))
    for i in range(a, b):
        x = dd(m["t"][i]); col = "#16a34a" if m["c"][i] >= m["o"][i] else "#dc2626"
        ax.plot([x, x], [m["l"][i], m["h"][i]], color=col, lw=0.8)
        ax.add_patch(Rectangle((x - 0.00018, min(m["o"][i], m["c"][i])), 0.00036, abs(m["c"][i] - m["o"][i]) + 1e-7, color=col))
    ax.add_patch(Rectangle((dd(r.x_kb), r.x_zlo), dd(r["s2.0"]) - dd(r.x_kb), r.x_zhi - r.x_zlo, color="#3b82f6", alpha=0.25))
    ax.text(dd(r.x_kb), r.x_zhi, f" FVG {r.zona}", fontsize=9, color="#1d4ed8", va="bottom")
    ax.axvline(dd(r.x_kb), color="#f59e0b", lw=1); ax.text(dd(r.x_kb), r.x_E, " rompe " + r.nivel, fontsize=9, color="#b45309", rotation=90, va="top")
    ax.axvline(dd(r.x_jt), color="#64748b", lw=0.8, ls=":"); ax.text(dd(r.x_jt), r.x_E, " toca FVG", fontsize=8, color="#475569", rotation=90, va="top")
    xi, xo = dd(r.t), dd(r["s2.0"])
    ax.hlines(r.x_ent, xi, xo, colors="k", lw=1); ax.hlines(r.x_sl, xi, xo, colors="#dc2626", lw=1.5)
    for R, col in ((0.5, "#86efac"), (1.0, "#22c55e"), (2.0, "#15803d")): ax.hlines(r[f"tp{R}"], xi, xo, colors=col, lw=1.3)
    ax.plot([xi], [r.x_ent], marker="^" if r.dir == 1 else "v", color="k", ms=10)
    res = " / ".join(f"{R}R {'✔' if r[f'w{R}'] else '✘'}" for R in (0.5, 1.0, 2.0))
    ax.set_title(f"{'COMPRA' if r.dir == 1 else 'VENTA'} {dt.datetime.fromtimestamp(int(r.t), _MAD):%Y-%m-%d %H:%M} Madrid · {r.nivel} · FVG {r.zona} · iFVG M{int(r.tf)} · stop {r.risk:.1f} pips · {res}", fontsize=10)
    ax.xaxis.set_major_formatter(md.DateFormatter("%H:%M")); ax.set_xlim(dd(t0), dd(t1)); ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"c2_{n}.png"), dpi=110); plt.close(fig)
    print(n, dt.datetime.fromtimestamp(int(r.t), _MAD), r.nivel, r.zona, res)
