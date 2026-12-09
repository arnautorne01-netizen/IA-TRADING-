"""Gráficos de la estrategia 2 (stop hunt + iFVG). Uso: python3 -I ejemplos_kz.py <pkl> <carpeta> [N] [TP_pips]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motor import cargar, remuestrear, _MAD
import numpy as np, pandas as pd, datetime as dt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.patches import Rectangle
df = pd.read_pickle(sys.argv[1]); out = sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 4; TP = float(sys.argv[4]) if len(sys.argv) > 4 else 20
os.makedirs(out, exist_ok=True); PIP = 1e-4
m1 = cargar("EURUSD"); T = m1["t"]; M3 = remuestrear(m1, int(os.environ.get("TF", 3))); M1 = m1
from motor import _salida
TF = int(os.environ.get("TF", 3)); HMIN = float(os.environ.get("HMIN", 13)); SEG = os.environ.get("SEG")
d = df[(df.tf == TF) & (df.hora >= HMIN) & (df.risk >= 5)].copy()
if SEG is not None: d = d[d.seg.fillna(0).astype(int) == int(SEG)]
def res(x):
    i = int(np.searchsorted(T, x.t)); px, mo, ts = _salida(m1, i, int(x.dir), x.x_ent, x.x_sl, x.x_ent + x.dir * TP * PIP, int(x.t) + 12 * 3600); return mo == "TP", int(ts)
rr = [res(x) for x in d.itertuples()]; d["gana"] = [a for a, _ in rr]; d["tsal"] = [b for _, b in rr]
rng = np.random.default_rng(4); sel = []
for w in [True, True, False, True, False] * 3:
    c = d[(d.gana == w) & ~d.index.isin(sel)]
    if len(c): sel.append(int(rng.choice(c.index)))
dd = lambda t: md.date2num(dt.datetime.fromtimestamp(int(t), _MAD).replace(tzinfo=None))
VERDE, ROJO = "#089981", "#f23645"
for n, ix in enumerate(sel[:N], 1):
    r = d.loc[ix]; s = int(r.dir)
    z0 = int(r.x_ts) - 3 * 3600; z1 = min(int(r.tsal), int(r.t) + 3 * 3600) + 20 * 60
    a, b = np.searchsorted(M3["t"], [z0, z1]); fig, ax = plt.subplots(figsize=(14, 7))
    for i in range(a, b):
        x = dd(M3["t"][i]); col = VERDE if M3["c"][i] >= M3["o"][i] else ROJO
        ax.plot([x, x], [M3["l"][i], M3["h"][i]], color=col, lw=1.1, zorder=3)
        ax.add_patch(Rectangle((x - 0.0006, min(M3["o"][i], M3["c"][i])), 0.0012, max(abs(M3["c"][i] - M3["o"][i]), 2e-5), fc=col, ec=col, zorder=4))
    niv = r.x_niv
    ax.hlines(niv, dd(z0), dd(z1), colors="#6366f1", lw=1.3, ls="--"); ax.text(dd(z0), niv, " LIQUIDEZ (mín/máx reciente)", color="#6366f1", fontsize=9, va="bottom" if s == 1 else "top")
    ax.add_patch(Rectangle((dd(r.x_ft), r.x_fl), dd(r.t) - dd(r.x_ft), r.x_fh - r.x_fl, fc="#f59e0b", alpha=0.5, ec="#b45309", zorder=2))
    ax.text(dd(r.x_ft), r.x_fh if s == -1 else r.x_fl, f" iFVG {TF}m", color="#b45309", fontsize=11, fontweight="bold", va="bottom" if s == -1 else "top")
    ax.axvline(dd(r.x_ts), color="#6366f1", ls=":", lw=1); ax.text(dd(r.x_ts), niv, " stop hunt", fontsize=9, color="#6366f1", rotation=90, va="bottom")
    xi, xo = dd(r.t), dd(min(int(r.tsal), z1)); tp = r.x_ent + s * TP * PIP
    ax.hlines(r.x_ent, xi, xo, colors="k", lw=1.2); ax.hlines(r.x_sl, xi, xo, colors=ROJO, lw=2); ax.hlines(tp, xi, xo, colors=VERDE, lw=2)
    ax.text(xo, r.x_sl, " stop", color=ROJO, fontsize=9, va="center"); ax.text(xo, tp, f" TP {TP:.0f} pips", color=VERDE, fontsize=9, va="center")
    ax.plot([xi], [r.x_ent], marker="^" if s == 1 else "v", color="k", ms=12, zorder=6)
    ys = [r.x_sl, tp, r.x_ent, niv]; ax.set_ylim(min(ys) - 3e-4, max(ys) + 3e-4); ax.set_xlim(dd(z0), dd(z1))
    ax.xaxis.set_major_formatter(md.DateFormatter("%H:%M")); ax.grid(alpha=0.15)
    ax.set_title(f"{'COMPRA' if s == 1 else 'VENTA'} {dt.datetime.fromtimestamp(int(r.t), _MAD):%Y-%m-%d %H:%M} Madrid · stop {r.risk:.1f} pips · {'GANA' if r.gana else 'PIERDE'}", fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"hunt_{n}.png"), dpi=100); plt.close(fig); print(n, "gana" if r.gana else "pierde")
