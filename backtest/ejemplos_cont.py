"""Gráficos de ejemplo de la estrategia de continuación. Uso: python3 -I ejemplos_cont.py <pkl> <carpeta_salida>"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motor import cargar, remuestrear, _MAD
import numpy as np, pandas as pd, datetime as dt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.patches import Rectangle
df = pd.read_pickle(sys.argv[1]); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
m5 = remuestrear(cargar("EURUSD"), 5)
d = df[(df.tf == 5) & (df.LB == 3)]
rng = np.random.default_rng(7)
elegidos = []
for w in (1, 1, 1, 0, 0, 0):
    c = d[(d.w2 == w) & ~d.index.isin(elegidos)]
    elegidos.append(int(rng.choice(c.index)))
dd = lambda t: md.date2num(dt.datetime.fromtimestamp(int(t), _MAD).replace(tzinfo=None))
for n, ix in enumerate(elegidos, 1):
    r = d.loc[ix]; t0, t1 = r.x_io - 3600, r.x_sal + 3600
    a, b = np.searchsorted(m5["t"], [t0, t1])
    fig, ax = plt.subplots(figsize=(13, 6.5))
    for i in range(a, b):
        x = dd(m5["t"][i]); col = "#16a34a" if m5["c"][i] >= m5["o"][i] else "#dc2626"
        ax.plot([x, x], [m5["l"][i], m5["h"][i]], color=col, lw=1)
        ax.add_patch(Rectangle((x - 0.0014, min(m5["o"][i], m5["c"][i])), 0.0028, abs(m5["c"][i] - m5["o"][i]) + 1e-7, color=col))
    E, O = r.x_E, r.x_orig; xa, xb = dd(r.x_io - 1800), dd(r.x_sal + 1800)
    for f, nom in ((0, "0"), (0.5, "0.5"), (0.618, "0.618"), (0.786, "0.786"), (1, "1")):
        p = E - f * (E - O); ax.hlines(p, xa, xb, colors="#64748b", lw=0.8, linestyles="--"); ax.text(xb, p, f" {nom}", fontsize=8, va="center", color="#64748b")
    ax.add_patch(Rectangle((dd(r.x_jf - 3600), r.x_zlo), dd(r.x_sal) - dd(r.x_jf - 3600), r.x_zhi - r.x_zlo, color="#3b82f6", alpha=0.25))
    ax.text(dd(r.x_jf - 3600), r.x_zhi, f" zona HTF ({r.zona})", fontsize=8, color="#1d4ed8", va="bottom")
    ax.axvline(dd(r.x_kb), color="#f59e0b", lw=1); ax.text(dd(r.x_kb), E, " rompe nivel " + r.nivel, fontsize=8, color="#b45309", rotation=90, va="top")
    x_in, x_out = dd(r.t), dd(r.x_sal)
    ax.hlines(r.x_ent, x_in, x_out, colors="k", lw=1); ax.hlines(r.x_sl, x_in, x_out, colors="#dc2626", lw=1.5); ax.hlines(r.x_tp, x_in, x_out, colors="#16a34a", lw=1.5)
    ax.plot([x_in], [r.x_ent], marker="^" if r.dir == 1 else "v", color="k", ms=10)
    ax.set_title(f"{'COMPRA' if r.dir == 1 else 'VENTA'} {dt.datetime.fromtimestamp(int(r.t), _MAD):%Y-%m-%d %H:%M} Madrid · {r.nivel} · entrada M{int(r.tf)} · {'TP +2R' if r.w2 else 'SL -1R'} · stop {r.risk:.1f} pips", fontsize=11)
    ax.xaxis.set_major_formatter(md.DateFormatter("%H:%M")); ax.set_xlim(dd(t0), dd(t1) + 0.02); ax.grid(alpha=0.2)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"cont_{n}.png"), dpi=110); plt.close(fig)
    print(n, dt.datetime.fromtimestamp(int(r.t), _MAD), "TP" if r.w2 else "SL", r.nivel, r.zona)
