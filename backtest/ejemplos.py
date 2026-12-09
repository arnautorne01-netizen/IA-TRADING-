"""Dibuja varias operaciones reales del backtest (ganadoras y perdedoras). Uso: python3 ejemplos.py carpeta_salida"""
import sys, os, random, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from motor import *
from motor import _MAD

UP, DN, INK, MUT, BLUE = "#13795b", "#b3261e", "#14213a", "#5b6880", "#2347b3"
NOM = {"Asia": "Asia", "Londres": "Londres", "PD": "PD", "PW": "PW"}

def etiqueta(niv, venta):
    lado = "máx" if venta else "mín"
    pdx = "PDH" if venta else "PDL"; pwx = "PWH" if venta else "PWL"
    m = {"Asia": f"{lado} Asia", "Londres": f"{lado} Londres", "PD": pdx, "PW": pwx}
    return " + ".join(m[x] for x in niv.split("+"))

def dibujar(m1, d, tr, ruta):
    t, o, h, l, c = d["t"], d["o"], d["h"], d["l"], d["c"]
    k, i3, s0 = tr["k"], tr["i3"], tr["s0"]
    venta = tr["dir"] == -1
    isal = int(np.searchsorted(t, tr["t_sal"] // 180 * 180))
    i0 = max(0, min(s0, i3 - 2) - 14); i1 = min(isal + 8, len(t) - 1)
    ent, sl, tp, lvl = tr["entrada"], tr["sl"], tr["tp"], tr["lvl"]
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=120)
    for i in range(i0, i1 + 1):
        col = UP if c[i] >= o[i] else DN
        ax.plot([i, i], [l[i], h[i]], color=col, lw=1.1, zorder=3)
        ax.add_patch(Rectangle((i - .32, min(o[i], c[i])), .64, max(abs(c[i] - o[i]), 1e-5), color=col, zorder=4))
    ax.plot([i0, i1 + .5], [lvl, lvl], color=BLUE, ls="--", lw=1.2, zorder=2)
    ax.text(i0 + .3, lvl, etiqueta(tr["niveles"], venta) + f"  {lvl:.5f}", color=BLUE, fontsize=10, va="bottom" if venta else "top", fontweight="bold")
    ax.add_patch(Rectangle((i3 - 2 - .4, tr["lo_g"]), k - (i3 - 2) + .9, tr["hi_g"] - tr["lo_g"], fc="#9a6200", alpha=.38, ec="#9a6200", zorder=2))
    ax.text(i3 - 2 - .3, tr["hi_g"] if venta else tr["lo_g"], "FVG", color="#9a6200", fontsize=9.5, fontweight="bold", va="bottom" if venta else "top")
    j = s0 + int(np.argmax(h[s0:k + 1]) if venta else np.argmin(l[s0:k + 1]))
    ax.plot([j], [h[j] if venta else l[j]], marker="v" if venta else "^", color=BLUE, ms=9, zorder=6)
    ax.text(j, (h[j] + 0.6e-4) if venta else (l[j] - 0.6e-4), "barrido", color=BLUE, fontsize=9.5, ha="center", va="bottom" if venta else "top", fontweight="bold")
    ax.add_patch(Rectangle((k + .5, min(ent, sl)), isal - k, abs(sl - ent), fc=DN, alpha=.13, zorder=1))
    ax.add_patch(Rectangle((k + .5, min(ent, tp)), isal - k, abs(tp - ent), fc=UP, alpha=.13, zorder=1))
    for y, tx, col in ((sl, "STOP", DN), (ent, "ENTRADA", INK), (tp, "OBJ 1,5R", UP)):
        ax.plot([k + .5, i1 + .5], [y, y], color=col, lw=1.3, zorder=2)
        ax.text(i1 + .8, y, f"{tx} {y:.5f}", color=col, fontsize=9.5, va="center", fontweight="bold")
    ax.plot([k], [c[k]], marker="o", color=INK, ms=7, zorder=7)
    mad = lambda i: dt.datetime.fromtimestamp(int(t[i]), dt.timezone.utc).astimezone(_MAD).strftime("%H:%M")
    ax.set_xticks(range(i0, i1 + 1, 6)); ax.set_xticklabels([mad(i) for i in range(i0, i1 + 1, 6)], color=MUT, fontsize=9)
    ax.set_xlim(i0 - 1, i1 + 13); ax.tick_params(axis="y", colors=MUT)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.4f"))
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#d5dbe5", lw=.6)
    f = hora_madrid(tr["t"])
    res = ("GANADORA  %+.1f R" % tr["R"]) if tr["R"] > 0 else ("PERDEDORA  %+.1f R" % tr["R"])
    ax.set_title(f"EURUSD · 3 min · {f:%d/%m/%Y} · entrada {f:%H:%M} (Madrid) · {'VENTA' if venta else 'COMPRA'} · stop {tr['riesgo']*1e4:.1f} pips\n{res} ({'objetivo' if tr['motivo']=='TP' else 'stop' if tr['motivo']=='SL' else 'cierre por tiempo'})",
                 loc="left", fontsize=12, color=(UP if tr["R"] > 0 else DN), fontweight="bold")
    plt.tight_layout(); plt.savefig(ruta); plt.close(fig)

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True)
    m1 = cargar("EURUSD"); d = remuestrear(m1, 3)
    tr = backtest(m1, Cfg(tf=3, objetivo="R1.5", coste=0.00005, min_rr=0))
    rng = random.Random(11); rng.shuffle(tr)
    bien = lambda x: 3e-4 <= x["riesgo"] <= 12e-4
    elegidas = []; usadas = set()
    for quiere in (("TP", -1), ("TP", 1), ("TP", -1), ("SL", -1), ("SL", 1), ("SL", -1)):
        for x in tr:
            dia = x["t"] // 86400
            if bien(x) and x["motivo"] == quiere[0] and x["dir"] == quiere[1] and dia not in usadas:
                elegidas.append(x); usadas.add(dia); break
    for n, x in enumerate(elegidas, 1):
        dibujar(m1, d, x, os.path.join(out, f"ejemplo_{n}.png")); print(n, hora_madrid(x["t"]), x["motivo"], "%.2fR" % x["R"], x["niveles"])
