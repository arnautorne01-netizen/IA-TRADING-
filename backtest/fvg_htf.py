"""FVG de temporalidad alta (15m, 30m, 1h, 2h, 3h, 4h) + iFVG en LTF tras el toque. RR fijo.
Entrada: cierre con cuerpo a través del iFVG (primer iFVG tras el toque). Stop según SLMODE:
  vela   = extremo de la vela que cierra el iFVG (la vela de entrada)
  ifvg   = extremo de las velas del iFVG (desde la primera vela del FVG invertido hasta la de entrada)
  swing  = extremo desde el toque de la zona hasta la entrada
Una operación abierta a la vez.
Uso: PAR=EURUSD HTFS=15,30,60,120,180,240 TF=3 SLMODE=vela python3 -I fvg_htf.py salida.pkl"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from motor import cargar, remuestrear, _salida, hora_madrid

E = os.environ.get
PAR = E("PAR", "EURUSD"); PIP = 1e-4; COSTE = float(E("COSTE", 0.3)) * PIP
HTFS = tuple(int(x) for x in E("HTFS", "15,30,60,120,180,240").split(","))
FVGMIN_Z = float(E("FVGMIN_Z", 1)); RR = float(E("RR", 2)); ESPERA = float(E("ESPERA_H", 24)) * 3600
FUERZA = float(E("FUERZA", 1.2)); CUERPO = float(E("CUERPO", 1)); FVGMIN = float(E("FVGMIN", 0.5))
RMIN = float(E("RMIN", 1)); RMAX = float(E("RMAX", 40)); BUFP = 0.2 * PIP; SLMODE = E("SLMODE", "vela")
TFS = tuple(int(x) for x in E("TF", "3").split(","))

m1 = cargar(PAR); T = m1["t"]
HTF = {}
for k in HTFS:
    D = dict(remuestrear(m1, k)); D.setdefault("end", D["t"] + k * 60); HTF[k] = D
LTF = {}
for k in TFS:
    D = dict(remuestrear(m1, k)); D.setdefault("end", D["t"] + k * 60); LTF[k] = D


def vt(d, s):
    return dict(t=d["t"], end=d["end"], o=s * d["o"], c=s * d["c"],
                h=(d["h"] if s == 1 else -d["l"]), l=(d["l"] if s == 1 else -d["h"]))


def zonas(s):
    out = []
    for k in HTFS:
        D = vt(HTF[k], s); h, l, end = D["h"], D["l"], D["end"]
        for i in range(2, len(h)):
            if l[i] > h[i - 2] and l[i] - h[i - 2] >= FVGMIN_Z * PIP:
                out.append((h[i - 2], l[i], int(end[i]), k))
    return out


def primer_ifvg(s, zlo, zhi, ttoque):
    best = None
    for tf in TFS:
        D = vt(LTF[tf], s); t, end, ho, hh, ll, cc = D["t"], D["end"], D["o"], D["h"], D["l"], D["c"]
        ia = max(int(np.searchsorted(t, ttoque - 3 * tf * 60)), 3)
        ib = int(np.searchsorted(end, ttoque + 12 * 3600, side="right")); fv = []
        for k in range(ia, min(ib, len(t))):
            if best is not None and int(end[k]) >= best[0]: break
            if t[k] - t[k - 1] > tf * 60 * 3: continue
            if hh[k] < ll[k - 2] and t[k - 2] >= ttoque - tf * 60 and (ll[k - 2] - hh[k]) >= FVGMIN * PIP \
                    and hh[k] <= zhi + 2 * PIP and ll[k - 2] >= zlo - 2 * PIP:
                fv.append((k, ll[k - 2]))
            hit = False
            for (i3, top) in fv:
                if k > i3 and cc[k] > top and ho[k] <= top and np.all(cc[i3 + 1:k] <= top) \
                        and (cc[k] - ho[k]) >= CUERPO * PIP \
                        and (cc[k] - ho[k]) >= FUERZA * (np.mean(np.abs(cc[max(0, k - 10):k] - ho[max(0, k - 10):k])) + 1e-12):
                    best = (int(end[k]), float(cc[k]), tf, float(ll[k]), float(ll[i3 - 2:k + 1].min()))
                    hit = True; break
            if hit: break
    return best


def operar(s, zlo, zhi, tz, ktf):
    lm = m1["l"] if s == 1 else -m1["h"]; cm = m1["c"] if s == 1 else -m1["c"]
    j0 = int(np.searchsorted(T, tz)); fin = min(int(np.searchsorted(T, tz + ESPERA)), len(T))
    if j0 >= fin: return None
    seg_l = lm[j0:fin]; toc = np.flatnonzero(seg_l <= zhi)
    if not len(toc): return None
    jt = j0 + int(toc[0])
    if cm[jt] < zlo: return None                                   # atraviesa la zona entera en el toque
    ifv = primer_ifvg(s, zlo, zhi, int(T[jt]))
    if ifv is None: return None
    t_ent, entrada, tf, low_vela, low_ifvg = ifv
    ient = int(np.searchsorted(T, t_ent))
    if ient >= len(T) - 2: return None
    if SLMODE == "vela": sl_v = low_vela - BUFP
    elif SLMODE == "ifvg": sl_v = low_ifvg - BUFP
    else: sl_v = lm[jt:ient].min() - BUFP
    riesgo = entrada - sl_v
    if not (RMIN * PIP <= riesgo <= RMAX * PIP): return None
    tp = entrada + RR * riesgo
    px, mo, tsal = _salida(m1, ient, s, s * entrada, s * sl_v, s * tp, t_ent + 12 * 3600)
    hm = hora_madrid(t_ent)
    return dict(t=t_ent, year=hm.year, dir=s, tf=tf, htf=ktf, risk=riesgo / PIP, R=((px - s * entrada) * s - COSTE) / riesgo,
                w=1 if mo == "TP" else 0, t_sal=int(tsal), hora=hm.hour + hm.minute / 60,
                entrada=s * entrada, sl=s * sl_v, tp=s * tp, ttoque=int(T[jt]), zlo=s * zlo, zhi=s * zhi)


def main(out):
    rows = []
    for s in (1, -1):
        for (zlo, zhi, tz, k) in zonas(s):
            r = operar(s, zlo, zhi, tz, k)
            if r: rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["t", "htf"], ascending=[True, False]).drop_duplicates(["t", "dir"]).reset_index(drop=True)
        keep = []; libre = 0
        for i, r in df.iterrows():
            if r.t >= libre: keep.append(i); libre = r.t_sal
        df = df.loc[keep].reset_index(drop=True)
    df.to_pickle(out); print(len(df), "operaciones")


if __name__ == "__main__":
    main(sys.argv[1])
