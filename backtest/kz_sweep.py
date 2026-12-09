"""Estrategia 2: stop hunt del máximo/mínimo de una killzone + iFVG -> objetivo 2R.
Killzones (hora de Madrid): Asia 02-05, Londres 08-11, NY 13-16. Sus máximos/mínimos son los niveles de liquidez.
1. El precio supera un nivel que nadie había superado desde que se formó (stop hunt).
2. Se forma un FVG a favor del barrido y una vela lo traspasa con cuerpo cerrando de vuelta dentro del nivel (iFVG) -> entrada.
3. Stop más allá del extremo del barrido. Objetivos 1R, 2R, 3R.
Uso: PAR=EURUSD python3 -I kz_sweep.py <salida.pkl>   (env: RMIN, FUERZA, CUERPO, FVGMIN, HORAS=8-16, ESPERA=90)"""
import sys, os, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motor import cargar, remuestrear, _salida, _MAD
import numpy as np, pandas as pd
PIP = 1e-4
PAR = os.environ.get("PAR", "EURUSD"); RMIN = float(os.environ.get("RMIN", 4)); FUERZA = float(os.environ.get("FUERZA", 1.2))
CUERPO = float(os.environ.get("CUERPO", 1)); FVGMIN = float(os.environ.get("FVGMIN", 0.5)); ESPERA = float(os.environ.get("ESPERA", 90)); BUF = float(os.environ.get("BUF", 0.2))
H0, H1 = [float(x) for x in os.environ.get("HORAS", "8-16").split("-")]
m1 = cargar(PAR); T = m1["t"]
LTF = {k: remuestrear(m1, k) for k in (1, 3, 5)}
for D in LTF.values(): D.setdefault("end", D["t"] + 60)
SES = {"Asia": (2, 5), "Londres": (8, 11), "NY": (13, 16)}
vt = lambda d, s: dict(t=d["t"], end=d["end"], o=s * d["o"], c=s * d["c"], h=(d["h"] if s == 1 else -d["l"]), l=(d["l"] if s == 1 else -d["h"]))
mk = lambda day, h: int((day.replace(hour=0, minute=0, second=0, microsecond=0) + dt.timedelta(hours=h)).timestamp())

def probar(s, nivel_v, tsweep, tfin, kind, rows):
    h = m1["h"] if s == 1 else -m1["l"]; l = m1["l"] if s == 1 else -m1["h"]
    jt = int(np.searchsorted(T, tsweep)); best = None
    for tf in (1, 3, 5):
        D = vt(LTF[tf], s); t, end, ho, hh, ll, cc = D["t"], D["end"], D["o"], D["h"], D["l"], D["c"]
        ia = max(int(np.searchsorted(t, tsweep - 3 * tf * 60)), 3); ib = int(np.searchsorted(end, tsweep + ESPERA * 60, side="right")); fv = []
        for k in range(ia, min(ib, len(t))):
            if t[k] - t[k - 1] > tf * 180: continue
            if hh[k] < ll[k - 2] and (ll[k - 2] - hh[k]) >= FVGMIN * PIP: fv.append((k, ll[k - 2]))
            hecho = False
            for (i3, top) in fv:
                if not (k > i3 and cc[k] > top and ho[k] <= top and np.all(cc[i3 + 1:k] <= top)): continue
                if (cc[k] - ho[k]) < CUERPO * PIP or (cc[k] - ho[k]) < FUERZA * (np.mean(np.abs(cc[max(0, k - 10):k] - ho[max(0, k - 10):k])) + 1e-12): continue
                if cc[k] <= nivel_v: continue                                  # debe cerrar de vuelta por dentro del nivel
                ient = int(np.searchsorted(T, end[k]))
                if ient <= jt + 1 or ient >= len(T) - 5 or T[ient] > tfin: continue
                entrada = cc[k]; sl_v = l[jt:ient].min() - BUF * PIP; riesgo = entrada - sl_v
                if not (RMIN * PIP <= riesgo <= 40 * PIP): continue
                hm = dt.datetime.fromtimestamp(int(end[k]), _MAD); hora = hm.hour + hm.minute / 60
                if not (H0 <= hora < H1): continue
                row = dict(t=int(end[k]), year=hm.year, dir=s, tf=tf, nivel=kind, risk=riesgo / PIP, hora=hora, x_ent=s * entrada, x_sl=s * sl_v, x_niv=s * nivel_v, x_ts=int(tsweep),
                           x_fh=s * (top if s == 1 else ll[i3]), x_fl=s * (ll[i3] if s == 1 else top), x_ft=int(t[i3]))
                for R in (1.0, 2.0, 3.0):
                    px, mo, tsal = _salida(m1, ient, s, s * entrada, s * sl_v, s * (entrada + R * riesgo), int(end[k]) + 12 * 3600)
                    row[f"w{R}"] = 1 if mo == "TP" else 0; row[f"s{R}"] = int(tsal)
                if best is None or row["t"] < best["t"]: best = row
                hecho = True; break
            if hecho: break
    if best: rows.append(best)

def main(out):
    rows = []; d0 = dt.datetime.fromtimestamp(int(T[0]), _MAD).replace(hour=0, minute=0, second=0, microsecond=0) + dt.timedelta(days=1)
    while int(d0.timestamp()) < int(T[-1]) - 86400:
        if d0.weekday() < 5:
            niveles = []
            for dd in (d0 - dt.timedelta(days=1), d0):
                for nom, (a, b) in SES.items():
                    ta, tb = mk(dd, a), mk(dd, b)
                    if tb > mk(d0, H1): continue
                    i, j = np.searchsorted(T, [ta, tb])
                    if j - i < 30: continue
                    niveles.append((nom + ("" if dd == d0 else " ayer"), m1["h"][i:j].max(), m1["l"][i:j].min(), tb))
            ini, fin = mk(d0, H0), mk(d0, H1)
            for kind, H, L, tb in niveles:
                a = int(np.searchsorted(T, tb)); b = int(np.searchsorted(T, fin))
                if b <= a: continue
                for s, nivel in ((-1, H), (1, L)):
                    seg_h = m1["h"][a:b] if s == -1 else -m1["l"][a:b]; lim = (H if s == -1 else -L) + 0.5 * PIP
                    ex = np.flatnonzero(seg_h > lim)
                    if not len(ex): continue
                    tsw = int(T[a + ex[0]])
                    if tsw < ini - 3600: continue                               # el nivel ya había sido barrido antes de la ventana
                    probar(s, s * nivel, tsw, fin + 3600, kind, rows)
        d0 += dt.timedelta(days=1)
    df = pd.DataFrame(rows).sort_values("t") if rows else pd.DataFrame()
    df.to_pickle(out); print(len(df), "operaciones")
if __name__ == "__main__": main(sys.argv[1])
