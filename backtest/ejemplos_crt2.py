"""Gráficos claros (velas japonesas) de la estrategia CRT. Uso: python3 -I ejemplos_crt2.py <pkl> <carpeta> [N]
Arriba: contexto M15 con la vela 1 del CRT, el objetivo y la zona. Abajo: zoom en el TF de entrada (M1/M3/M5)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motor import cargar, remuestrear, _MAD
import numpy as np, pandas as pd, datetime as dt
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md
from matplotlib.patches import Rectangle
df = pd.read_pickle(sys.argv[1]); out = sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 8
os.makedirs(out, exist_ok=True)
m1 = cargar("EURUSD"); T = m1["t"]; TF = {1: m1, 3: remuestrear(m1, 3), 5: remuestrear(m1, 5), 15: remuestrear(m1, 15)}
TPCRT = int(os.environ.get("TPCRT", 0))
d = df[(df.hora >= 8) & (df.hora < 11) & (df.risk >= 4)]
if TPCRT: d = d[(d.rr_crt * d.risk >= 15) & (d.risk >= 5)]
rng = np.random.default_rng(23); sel = []
for w in [1, 0] * N:
    c = d[(d["wcrt" if TPCRT else "w2.0"] == w) & ~d.index.isin(sel)]
    if len(c): sel.append(int(rng.choice(c.index)))
dd = lambda t: md.date2num(dt.datetime.fromtimestamp(int(t), _MAD).replace(tzinfo=None))
VERDE, ROJO = "#089981", "#f23645"
def velas(ax, D, t0, t1, w):
    a, b = np.searchsorted(D["t"], [t0, t1])
    for i in range(a, b):
        x = dd(D["t"][i]); up = D["c"][i] >= D["o"][i]; col = VERDE if up else ROJO
        ax.plot([x, x], [D["l"][i], D["h"][i]], color=col, lw=1.1, zorder=3)
        ax.add_patch(Rectangle((x - w / 2, min(D["o"][i], D["c"][i])), w, max(abs(D["c"][i] - D["o"][i]), 2e-5), fc=col, ec=col, zorder=4))
    seg = slice(a, b); return D["l"][seg].min(), D["h"][seg].max()
for n, ix in enumerate(sel[:N], 1):
    r = d.loc[ix]; kc = int(r.crt) * 3600; c2e = int(r.x_ts); c2s = c2e - kc; c1s = c2s - kc
    a1, b1 = np.searchsorted(T, [c1s, c2s])
    if b1 <= a1: continue
    hi1, lo1 = m1["h"][a1:b1].max(), m1["l"][a1:b1].min()
    tsal = int(r["s2.0"]); tf = int(r.tf)
    fig, (a, b) = plt.subplots(2, 1, figsize=(14, 11), gridspec_kw=dict(height_ratios=[1, 1.25]))
    # --- contexto M15
    tsal = int(r["scrt"]) if TPCRT else tsal
    t0, t1 = c1s - 1800, max(tsal, int(r.t)) + 5400
    lo, hi = velas(a, TF[15], t0, t1, 0.007)
    a.add_patch(Rectangle((dd(c1s), lo1), dd(c2s) - dd(c1s), hi1 - lo1, fc="#a855f7", alpha=0.12, ec="#7e22ce", lw=1))
    a.text(dd(c1s), hi1, f" vela 1 CRT {int(r.crt)}h", color="#7e22ce", fontsize=10, va="bottom")
    a.axvspan(dd(c2s), dd(c2e), color="#f59e0b", alpha=0.10); a.text(dd(c2s), lo, " vela 2 (barre y cierra dentro)", fontsize=9, color="#b45309", va="bottom")
    a.hlines(r.x_obj, dd(c2e), dd(t1), colors="#7e22ce", lw=2.2); a.text(dd(c2e), r.x_obj, " OBJETIVO CRT", color="#7e22ce", fontsize=10, va="bottom", fontweight="bold")
    a.add_patch(Rectangle((dd(r.x_jt) - 0.01, r.x_zlo), dd(t1) - dd(r.x_jt) + 0.01, r.x_zhi - r.x_zlo, fc="#3b82f6", alpha=0.35, ec="#1d4ed8"))
    a.text(dd(r.x_jt), r.x_zhi, f" {r.zona}", color="#1d4ed8", fontsize=11, va="bottom", fontweight="bold")
    a.axvline(dd(r.t), color="k", ls=":", lw=1); a.set_xlim(dd(t0), dd(t1)); a.set_title("Contexto M15")
    # --- zoom TF de entrada
    z0, z1 = int(r.x_jt) - 40 * 60, min(tsal, int(r.t) + 90 * 60) + 15 * 60
    w = {1: 0.0004, 3: 0.0013, 5: 0.0022}[tf]
    velas(b, TF[tf], z0, z1, w)
    b.add_patch(Rectangle((dd(r.x_jt) - 0.01, r.x_zlo), dd(z1) - dd(r.x_jt) + 0.01, r.x_zhi - r.x_zlo, fc="#3b82f6", alpha=0.35, ec="#1d4ed8", zorder=1))
    b.text(dd(z0), r.x_zhi, f" {r.zona}", color="#1d4ed8", fontsize=11, va="bottom", fontweight="bold")
    if "x_fh" in r and not pd.isna(r.x_fh):                      # el FVG que se invierte (iFVG) y la vela que lo traspasa con cuerpo
        b.add_patch(Rectangle((dd(r.x_ft), r.x_fl), dd(r.t) - dd(r.x_ft), r.x_fh - r.x_fl, fc="#f59e0b", alpha=0.45, ec="#b45309", zorder=2))
        b.text(dd(r.x_ft), r.x_fh if r.dir == -1 else r.x_fl, f" iFVG {tf}m", color="#b45309", fontsize=11, fontweight="bold", va="bottom" if r.dir == -1 else "top")
        b.annotate("cierre con cuerpo", (dd(r.t), r.x_ent), xytext=(dd(r.t) - 0.012, r.x_ent + (6e-4 if r.dir == 1 else -6e-4)), fontsize=9, arrowprops=dict(arrowstyle="->"))
    xi, xo = dd(r.t), dd(min(tsal, z1))
    b.hlines(r.x_ent, xi, xo, colors="k", lw=1.2); b.text(xo, r.x_ent, " entrada", fontsize=9, va="center")
    b.hlines(r.x_sl, xi, xo, colors=ROJO, lw=2); b.text(xo, r.x_sl, " stop", color=ROJO, fontsize=9, va="center")
    tpv = r.x_obj if TPCRT else r.x_tp2
    b.hlines(tpv, xi, xo, colors=VERDE, lw=2); b.text(xo, tpv, " TP liquidez CRT" if TPCRT else " TP 2R", color=VERDE, fontsize=9, va="center")
    if r.x_obj < max(r.x_tp2, r.x_ent) + 15e-4 and r.x_obj > min(r.x_tp2, r.x_ent) - 15e-4: b.hlines(r.x_obj, xi, xo, colors="#7e22ce", lw=2)
    b.plot([xi], [r.x_ent], marker="^" if r.dir == 1 else "v", color="k", ms=12, zorder=6)
    b.set_xlim(dd(z0), dd(z1)); b.set_title(f"Entrada en M{tf}: la vela cierra con cuerpo traspasando el iFVG")
    res = (f"TP en la liquidez del CRT: {'✔ GANA' if r.wcrt else '✘ PIERDE'} ({r.rr_crt:.1f}R)") if TPCRT else " / ".join(f"{R}R {'✔' if r[f'w{R}'] else '✘'}" for R in ("0.5", "1.0", "2.0"))
    fig.suptitle(f"{'COMPRA' if r.dir == 1 else 'VENTA'} {dt.datetime.fromtimestamp(int(r.t), _MAD):%Y-%m-%d %H:%M} Madrid · {r.dist:.0f} pips al objetivo · stop {r.risk:.1f} pips · {res}", fontsize=13)
    for ax in (a, b):
        ax.xaxis.set_major_formatter(md.DateFormatter("%H:%M")); ax.grid(alpha=0.15); ax.set_facecolor("#ffffff")
    ys = [r.x_sl, (r.x_obj if TPCRT else r.x_tp2), r.x_ent, r.x_zlo, r.x_zhi]; b.set_ylim(min(ys) - 2e-4, max(ys) + 2e-4) if (max(ys) - min(ys)) < 40e-4 else None
    fig.tight_layout(rect=[0, 0, 1, 0.97]); fig.savefig(os.path.join(out, f"kz_{n}.png"), dpi=100); plt.close(fig)
    print(n, dt.datetime.fromtimestamp(int(r.t), _MAD), r.zona, res)
