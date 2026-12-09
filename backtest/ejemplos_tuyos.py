"""Tus operaciones reales/backtest de la bitácora dibujadas sobre mis datos. Uso: python3 -I ejemplos_tuyos.py <carpeta_json> <salida> <fecha-hora ...>  (ej. 2025-11-19T08:55)"""
import sys, os, json, glob, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motor import cargar, remuestrear, _MAD
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.patches import Rectangle
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
m1 = cargar("EURUSD"); T = m1["t"]; M5 = remuestrear(m1, 5); M1 = m1
tr = {}
for f in glob.glob(os.path.join(src, "*.json")):
    d = json.load(open(f)); d = d.get("data", d)
    if d.get("pair") == "EURUSD": tr[d["date"] + "T" + d["time"]] = d
dd = lambda t: md.date2num(dt.datetime.fromtimestamp(int(t), _MAD).replace(tzinfo=None))
def velas(ax, D, a, b, w):
    for i in range(a, b):
        x = dd(D["t"][i]); col = "#089981" if D["c"][i] >= D["o"][i] else "#f23645"
        ax.plot([x, x], [D["l"][i], D["h"][i]], color=col, lw=1.1, zorder=3)
        ax.add_patch(Rectangle((x - w / 2, min(D["o"][i], D["c"][i])), w, max(abs(D["c"][i] - D["o"][i]), 2e-5), fc=col, ec=col, zorder=4))
def kz(day, h0, h1):                                   # máximo y mínimo de una killzone (hora Madrid)
    a = int(dt.datetime.fromisoformat(day + f"T{h0:02d}:00").replace(tzinfo=_MAD).timestamp()); b = a + (h1 - h0) * 3600
    i, j = np.searchsorted(T, [a, b]); return (m1["h"][i:j].max(), m1["l"][i:j].min()) if j > i else (None, None)
for k in sys.argv[3:]:
    d = tr[k]; ts = int(dt.datetime.fromisoformat(k).replace(tzinfo=_MAD).timestamp()); s = 1 if d["direction"] == "Long" else -1
    z0, z1 = ts - 4 * 3600, ts + 3 * 3600; a, b = np.searchsorted(M5["t"], [z0, z1])
    fig, ax = plt.subplots(figsize=(14, 7)); velas(ax, M5, a, b, 0.0022)
    for nom, (h0, h1), col in (("Asia", (2, 5), "#6366f1"), ("Londres", (8, 11), "#f59e0b"), ("NY", (13, 16), "#0ea5e9")):
        H, L = kz(d["date"], h0, h1)
        if H is None: continue
        x0 = dd(int(dt.datetime.fromisoformat(d["date"] + f"T{h0:02d}:00").replace(tzinfo=_MAD).timestamp()))
        if x0 > dd(z1): continue
        ax.hlines([H, L], max(x0, dd(z0)), dd(z1), colors=col, lw=1, ls="--"); ax.text(dd(z0), H, f" máx {nom}", color=col, fontsize=8, va="bottom"); ax.text(dd(z0), L, f" mín {nom}", color=col, fontsize=8, va="top")
    xi = dd(ts); xo = dd(ts + 2 * 3600)
    ax.hlines(d["entry"], xi, xo, colors="k", lw=1.3); ax.hlines(d["stop_loss"], xi, xo, colors="#f23645", lw=2); ax.hlines(d["take_profit"], xi, xo, colors="#089981", lw=2)
    ax.plot([xi], [d["entry"]], marker="^" if s == 1 else "v", color="k", ms=13, zorder=6)
    ys = [d["entry"], d["stop_loss"], d["take_profit"]]; lo, hi = min(ys), max(ys); ax.set_ylim(lo - (hi - lo) * 0.5, hi + (hi - lo) * 0.5)
    ax.set_xlim(dd(z0), dd(z1)); ax.xaxis.set_major_formatter(md.DateFormatter("%H:%M")); ax.grid(alpha=0.15)
    ax.set_title(f"TU operación: {d['direction']} {k.replace('T',' ')} Madrid · {d['timeframe']} · {d['result']} · {d.get('setup','')[:90]}", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"tuya_{k.replace(':','')}.png"), dpi=100); plt.close(fig); print(k)
