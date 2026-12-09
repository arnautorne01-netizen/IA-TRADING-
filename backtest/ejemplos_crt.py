"""Gráficos de la estrategia CRT. Uso: python3 -I ejemplos_crt.py <pkl> <carpeta>"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motor import cargar, remuestrear, _MAD
import numpy as np, pandas as pd, datetime as dt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.patches import Rectangle
df = pd.read_pickle(sys.argv[1]); out = sys.argv[2]; os.makedirs(out, exist_ok=True)
m1 = cargar("EURUSD"); T = m1["t"]; m5 = remuestrear(m1, 5)
d = df if len(sys.argv) > 3 else df[(df.tf == 3) & (df.crt >= 3)]
rng = np.random.default_rng(5); el = []
for w in (1, 1, 1, 0, 0, 0):
    c = d[(d["w2.0"] == w) & ~d.index.isin(el)]; el.append(int(rng.choice(c.index)))
dd = lambda t: md.date2num(dt.datetime.fromtimestamp(int(t), _MAD).replace(tzinfo=None))
for n, ix in enumerate(el, 1):
    r = d.loc[ix]; kc = int(r.crt) * 3600; c2e = int(r.x_ts); c2s = c2e - kc; c1s = c2s - kc
    a1, b1 = np.searchsorted(T, [c1s, c2s]); a2, b2 = np.searchsorted(T, [c2s, c2e])
    hi1, lo1 = m1["h"][a1:b1].max(), m1["l"][a1:b1].min()
    t0, t1 = c1s, int(r["s2.0"]) + 3600
    a, b = np.searchsorted(m5["t"], [t0, t1])
    fig, ax = plt.subplots(figsize=(13, 6.5))
    for i in range(a, b):
        x = dd(m5["t"][i]); col = "#16a34a" if m5["c"][i] >= m5["o"][i] else "#dc2626"
        ax.plot([x, x], [m5["l"][i], m5["h"][i]], color=col, lw=0.7)
        ax.add_patch(Rectangle((x - 0.0013, min(m5["o"][i], m5["c"][i])), 0.0026, abs(m5["c"][i] - m5["o"][i]) + 1e-7, color=col))
    ax.add_patch(Rectangle((dd(c1s), lo1), dd(c2s) - dd(c1s), hi1 - lo1, color="#a855f7", alpha=0.10)); ax.text(dd(c1s), hi1, f" vela 1 ({int(r.crt)}h)", fontsize=9, color="#7e22ce", va="bottom")
    ax.hlines([hi1, lo1], dd(c1s), dd(r["s2.0"]) + 0.03, colors="#a855f7", lw=0.8, ls="--")
    ax.axvspan(dd(c2s), dd(c2e), color="#f59e0b", alpha=0.08); ax.text(dd(c2s), hi1, " vela 2 (barre y cierra dentro)", fontsize=8, color="#b45309", va="top")
    ax.hlines(r.x_obj, dd(c2e), dd(r["s2.0"]) + 0.03, colors="#a855f7", lw=2); ax.text(dd(c2e), r.x_obj, " OBJETIVO CRT", fontsize=9, color="#7e22ce", va="bottom")
    ax.add_patch(Rectangle((dd(r.x_jt) - 0.01, r.x_zlo), dd(r["s2.0"]) - dd(r.x_jt) + 0.01, r.x_zhi - r.x_zlo, color="#3b82f6", alpha=0.3)); ax.text(dd(r.x_jt) - 0.01, r.x_zhi, f" {r.zona}", fontsize=9, color="#1d4ed8", va="bottom")
    xi, xo = dd(r.t), dd(r["s2.0"])
    ax.hlines(r.x_ent, xi, xo, colors="k", lw=1); ax.hlines(r.x_sl, xi, xo, colors="#dc2626", lw=1.5); ax.hlines(r.x_tp2, xi, xo, colors="#15803d", lw=1.5)
    ax.plot([xi], [r.x_ent], marker="^" if r.dir == 1 else "v", color="k", ms=10)
    res = " / ".join(f"{R}R {'✔' if r[f'w{R}'] else '✘'}" for R in ("0.5", "1.0", "2.0"))
    ax.set_title(f"{'COMPRA' if r.dir == 1 else 'VENTA'} {dt.datetime.fromtimestamp(int(r.t), _MAD):%Y-%m-%d %H:%M} Madrid · CRT {int(r.crt)}h · {r.zona} · iFVG M{int(r.tf)} · {r.dist:.0f} pips al objetivo · stop {r.risk:.1f} · {res}", fontsize=10)
    ax.xaxis.set_major_formatter(md.DateFormatter("%d %H:%M")); ax.set_xlim(dd(t0), dd(t1)); ax.grid(alpha=0.2)
    lo = min(lo1, r.x_sl, r.x_zlo) - 3e-4 if r.dir == 1 else None
    fig.tight_layout(); fig.savefig(os.path.join(out, f"crt_{n}.png"), dpi=110); plt.close(fig)
    print(n, dt.datetime.fromtimestamp(int(r.t), _MAD), f"CRT {int(r.crt)}h", r.zona, res)
