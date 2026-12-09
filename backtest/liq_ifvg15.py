"""Toma de liquidez + iFVG de 15 minutos o superior, RR fijo.
Nivel = mínimo/máximo reciente (últimas LOOK horas, al menos 30 min de antigüedad) que se barre (stop hunt).
Entrada: primer iFVG de TF >= TFMIN (15 por defecto) que se forme tras el barrido, cierre de vuelta por dentro del nivel.
Stop en el swing (extremo desde el barrido hasta la entrada) + BUF. Objetivo RR fijo (2R). Coste 0.3 pips.
Uso: PAR=EURUSD LOOK=3 TFMIN=15 RR=2 python3 -I liq_ifvg15.py salida.pkl"""
import sys, os, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from motor import cargar, remuestrear, _salida, _MAD

E = os.environ.get
PAR = E("PAR", "EURUSD"); PIP = 1e-4; COSTE = 0.3 * PIP
LOOK = float(E("LOOK", 3)); RR = float(E("RR", 2)); TFS = tuple(int(x) for x in E("TFS", "15").split(","))
FUERZA = float(E("FUERZA", 1.2)); CUERPO = float(E("CUERPO", 1)); FVGMIN = float(E("FVGMIN", 0.5))
ESPERA = float(E("ESPERA", 240)); BUF = float(E("BUF", 0.2)); RMIN = float(E("RMIN", 1)); RMAX = float(E("RMAX", 40))
H0, H1 = [float(x) for x in E("HORAS", "0-24").split("-")]

m1 = cargar(PAR); T = m1["t"]
M5 = remuestrear(m1, 5); t5, h5, l5 = M5["t"], M5["h"], M5["l"]
LTF = {k: remuestrear(m1, k) for k in TFS}
for k in TFS: LTF[k] = dict(LTF[k]); LTF[k].setdefault("end", LTF[k]["t"] + k * 60)
vt = lambda d, s: dict(t=d["t"], end=d["end"], o=s * d["o"], c=s * d["c"], h=(d["h"] if s == 1 else -d["l"]), l=(d["l"] if s == 1 else -d["h"]))


def probar(s, nivel_v, tsweep, rows):
    h = m1["h"] if s == 1 else -m1["l"]; l = m1["l"] if s == 1 else -m1["h"]
    jt = int(np.searchsorted(T, tsweep)); best = None
    for tf in TFS:
        D = vt(LTF[tf], s); t, end, ho, hh, ll, cc = D["t"], D["end"], D["o"], D["h"], D["l"], D["c"]
        ia = max(int(np.searchsorted(t, tsweep - 3 * tf * 60)), 3)
        ib = int(np.searchsorted(end, tsweep + ESPERA * 60, side="right")); fv = []
        for k in range(ia, min(ib, len(t))):
            if t[k] - t[k - 1] > tf * 180: continue
            if hh[k] < ll[k - 2] and (ll[k - 2] - hh[k]) >= FVGMIN * PIP: fv.append((k, ll[k - 2], hh[k]))
            for (i3, top, fbot) in fv:
                if not (k > i3 and cc[k] > top and ho[k] <= top and np.all(cc[i3 + 1:k] <= top)): continue
                if (cc[k] - ho[k]) < CUERPO * PIP or (cc[k] - ho[k]) < FUERZA * (np.mean(np.abs(cc[max(0, k - 10):k] - ho[max(0, k - 10):k])) + 1e-12): continue
                if cc[k] <= nivel_v: continue                       # debe cerrar de vuelta por dentro del nivel barrido
                ient = int(np.searchsorted(T, end[k]))
                if ient <= jt + 1 or ient >= len(T) - 5: continue
                entrada = cc[k]; sl_v = l[jt:ient].min() - BUF * PIP; riesgo = entrada - sl_v
                if not (RMIN * PIP <= riesgo <= RMAX * PIP): continue
                hm = dt.datetime.fromtimestamp(int(end[k]), _MAD); hora = hm.hour + hm.minute / 60
                if not (H0 <= hora < H1): continue
                tp = entrada + RR * riesgo
                px, mo, tsal = _salida(m1, ient, s, s * entrada, s * sl_v, s * tp, int(end[k]) + 12 * 3600)
                row = dict(t=int(end[k]), year=hm.year, dir=s, tf=tf, risk=riesgo / PIP, hora=hora,
                           R=((px - s * entrada) * s - COSTE) / riesgo, w=1 if mo == "TP" else 0, t_sal=int(tsal))
                if best is None or row["t"] < best["t"]: best = row
                break
            if best is not None: break
        if best is not None: break
    if best: rows.append(best)


def main(out):
    rows = []
    nb = int(LOOK * 12)
    libre = {1: 0, -1: 0}
    for i in range(nb + 6, len(t5) - 2):
        hm = dt.datetime.fromtimestamp(int(t5[i]), _MAD); hh = hm.hour + hm.minute / 60
        if hm.weekday() > 4: continue
        if t5[i] - t5[i - nb] > (LOOK + 6) * 3600: continue
        for s in (1, -1):
            if t5[i] < libre[s]: continue
            lowv = l5 if s == 1 else -h5
            nivel = lowv[i - nb:i - 6].min()
            if lowv[i - 6:i].min() <= nivel: continue                 # el nivel ya se tocó en los últimos 30 min
            n0 = len(rows); probar(s, nivel, int(t5[i]), rows)
            if len(rows) > n0: libre[s] = rows[-1]["t_sal"]
    df = pd.DataFrame(rows)
    if len(df): df = df.sort_values("t").reset_index(drop=True)
    df.to_pickle(out); print(len(df), "operaciones")


if __name__ == "__main__":
    main(sys.argv[1])
