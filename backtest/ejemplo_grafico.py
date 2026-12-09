"""Dibuja una operación real del motor paso a paso. Uso: python3 ejemplo_grafico.py AAAA-MM-DDTHH:MM salida.png"""
import sys, os, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from motor import *

m1 = cargar("EURUSD"); d = remuestrear(m1, 3)
t0 = dt.datetime.strptime(sys.argv[1], "%Y-%m-%dT%H:%M").replace(tzinfo=dt.timezone.utc).timestamp()
tr = [x for x in backtest(m1, Cfg(tf=3, objetivo="R1.5", coste=0.00005, min_rr=0)) if x["t"] == t0][0]
t, o, h, l, c = d["t"], d["o"], d["h"], d["l"], d["c"]
k = int(np.flatnonzero(d["end"] == tr["t"])[0]); i3 = k - tr["f_edad_hueco"]; s0 = k - tr["f_barras_barrido"]
dia = int(t0 // 86400) * 86400
a = (m1["t"] >= dia) & (m1["t"] < dia + 6 * 3600); rhi, rlo = m1["h"][a].max(), m1["l"][a].min()
gap_lo, gap_hi = h[i3 - 2], l[i3]
isal = int(np.searchsorted(t, tr["t_sal"] // 180 * 180))
i0 = int(np.searchsorted(t, dia + 6.4 * 3600)); i1 = min(isal + 8, len(t) - 1)
pip = 1e4
fig, ax = plt.subplots(figsize=(13, 7.2), dpi=130)
UP, DN, INK, MUT = "#13795b", "#b3261e", "#14213a", "#5b6880"
for i in range(i0, i1 + 1):
    col = UP if c[i] >= o[i] else DN
    ax.plot([i, i], [l[i], h[i]], color=col, lw=1.2, zorder=3)
    ax.add_patch(Rectangle((i - .32, min(o[i], c[i])), .64, max(abs(c[i] - o[i]), 1e-5), color=col, zorder=4))
ax.axhline(rhi, color="#2347b3", ls="--", lw=1.2)
ax.text(i0 + .3, rhi + .15e-4, "máximo de Asia (0:00–6:00 UTC)", color="#2347b3", fontsize=10, va="bottom")
ax.add_patch(Rectangle((i3 - 2 - .4, gap_lo), k - (i3 - 2) + .9, gap_hi - gap_lo, fc="#9a6200", alpha=.35, ec="#9a6200", zorder=2))
ent, sl, tp = tr["entrada"], tr["sl"], tr["tp"]
ax.add_patch(Rectangle((k + .5, ent), isal - k, sl - ent, fc=DN, alpha=.13, zorder=1))
ax.add_patch(Rectangle((k + .5, tp), isal - k, ent - tp, fc=UP, alpha=.13, zorder=1))
for y, tx, col in ((sl, "STOP", DN), (ent, "ENTRADA (venta)", INK), (tp, "OBJETIVO 1,5 R", UP)):
    ax.plot([k + .5, i1 + .5], [y, y], color=col, lw=1.4, zorder=2)
    ax.text(i1 + .8, y, f"{tx}  {y:.5f}", color=col, fontsize=10, va="center", fontweight="bold")
def nota(n, x, y, texto, tx, ty):
    ax.annotate(f"{n}  {texto}", (x, y), xytext=(tx, ty), fontsize=10.5, color=INK, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2), bbox=dict(boxstyle="round,pad=.35", fc="white", ec=INK, lw=1), zorder=10)
j = s0 + int(np.argmax(h[s0:k + 1]))
top = max(h[i0:i1 + 1].max(), sl) + 4e-4; bot = tp - 3e-4
nota("①", j, h[j], f"BARRIDO: supera el máximo de Asia\ny llega a {h[j]:.5f}", i0 + 1, top - 0.3e-4)
nota("②", i3 - 1, (gap_lo + gap_hi) / 2, f"FVG alcista ({(gap_hi-gap_lo)*pip:.1f} pips):\nel hueco que dejó la subida", i0 + 1, top - 3.6e-4)
nota("③", k, c[k], "La vela CIERRA por debajo del FVG:\nsu cuerpo lo atraviesa → iFVG", i0 + 1, ent - 8.5e-4)
nota("④", k, ent, f"Entras al cierre de esa vela.\nStop = máximo del barrido ({(sl-ent)*pip:.1f} pips)", k + 4, top - 0.3e-4)
nota("⑤", isal, tp, "El precio llega al objetivo\n(+1,5 R, menos el spread)", isal - 9, bot + 0.2e-4)
ax.set_ylim(bot - 1e-4, top + 1e-4)
tt = lambda i: dt.datetime.fromtimestamp(t[i], dt.timezone.utc).strftime("%H:%M")
ax.set_xticks(range(i0, i1 + 1, 5)); ax.set_xticklabels([tt(i) for i in range(i0, i1 + 1, 5)], color=MUT, fontsize=9)
ax.set_xlim(i0 - 1, i1 + 14); ax.tick_params(axis="y", colors=MUT)
ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.4f"))
for s in ("top", "right"): ax.spines[s].set_visible(False)
f = dt.datetime.fromtimestamp(t0, dt.timezone.utc)
ax.set_title(f"EURUSD · velas de 3 minutos · {f:%d/%m/%Y} · hora UTC\nBarrido de la sesión + iFVG: una operación real del backtest", loc="left", fontsize=13, color=INK, fontweight="bold")
ax.grid(axis="y", color="#d5dbe5", lw=.6)
plt.tight_layout(); plt.savefig(sys.argv[2]); print("ok", tr["R"], tr["motivo"])
