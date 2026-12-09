"""FVG de M15 (>= FVGMIN15 pips) + iFVG en LTF dentro de la zona tras el toque. Stop en el swing desde el toque,
objetivo fijo RR (2R por defecto). Del toque se toma SOLO el primer iFVG que se genera (prioridad al primero).
Como máximo una operación abierta a la vez (las señales que llegan con una operación abierta se descartan).

Uso: PAR=EURUSD TF=3 python3 -I fvg15.py salida.pkl
Env: FVGMIN15 (15), TF (3; 1,3,5 o lista "1,3"), RR (2), ESPERA_H (24: horas máx. de vida de la zona),
     FUERZA (1.2), CUERPO (1), FVGMIN (0.5), RMIN (1), RMAX (40), HORAS_ENT (0-24, hora Madrid del iFVG)."""
import sys, os, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from motor import cargar, remuestrear, _salida, hora_madrid, _MAD

E = os.environ.get
PAR = E("PAR", "EURUSD"); PIP = 1e-4; COSTE = 0.3 * PIP
FVG15 = float(E("FVGMIN15", 15)); RR = float(E("RR", 2)); ESPERA = float(E("ESPERA_H", 24)) * 3600
FUERZA = float(E("FUERZA", 1.2)); CUERPO = float(E("CUERPO", 1)); FVGMIN = float(E("FVGMIN", 0.5))
RMIN = float(E("RMIN", 1)); RMAX = float(E("RMAX", 40)); BUFP = 0.2 * PIP
TFS = tuple(int(x) for x in E("TF", "3").split(","))
H0, H1 = [float(x) for x in E("HORAS_ENT", "0-24").split("-")]

m1 = cargar(PAR); T = m1["t"]
M15 = remuestrear(m1, 15)
M15 = dict(M15); M15.setdefault("end", M15["t"] + 15 * 60)
LTF = {k: remuestrear(m1, k) for k in TFS}
for k in LTF: LTF[k] = dict(LTF[k]); LTF[k].setdefault("end", LTF[k]["t"] + k * 60)


def vt(d, s):
    """Coordenadas transformadas: s=1 normal, s=-1 espejo (un short es un long espejado)."""
    return dict(t=d["t"], end=d["end"], o=s * d["o"], c=s * d["c"],
                h=(d["h"] if s == 1 else -d["l"]), l=(d["l"] if s == 1 else -d["h"]))


def zonas_fvg15(s):
    """FVG de M15 de tamaño >= FVG15 pips. Devuelve lista (zlo, zhi, t_formado, i_formado)."""
    D = vt(M15, s); h, l, end = D["h"], D["l"], D["end"]
    out = []
    for i in range(2, len(h)):
        if l[i] > h[i - 2] and l[i] - h[i - 2] >= FVG15 * PIP:
            out.append((h[i - 2], l[i], int(end[i]), i))
    return out


def primer_ifvg(s, zlo, zhi, t_toque_idx_T, ttoque):
    """Desde el toque, primer iFVG (FVG LTF invertido dentro de la zona, cerrado a través de él con cuerpo).
    Devuelve (k_entrada_t_end, entrada, tf, t_ftf) o None."""
    best = None
    for tf in TFS:
        D = vt(LTF[tf], s); t, end, ho, hh, ll, cc = D["t"], D["end"], D["o"], D["h"], D["l"], D["c"]
        ia = max(int(np.searchsorted(t, ttoque - 3 * tf * 60)), 3)
        ib = int(np.searchsorted(end, ttoque + 12 * 3600, side="right"))
        fv = []
        for k in range(ia, min(ib, len(t))):
            if t[k] - t[k - 1] > tf * 60 * 3: continue
            # FVG bajista LTF formado tras el toque y dentro de la zona
            if hh[k] < ll[k - 2] and t[k - 2] >= ttoque - tf * 60 and (ll[k - 2] - hh[k]) >= FVGMIN * PIP \
                    and hh[k] <= zhi + 2 * PIP and ll[k - 2] >= zlo - 2 * PIP:
                fv.append((k, ll[k - 2], hh[k]))
            for (i3, top, fbot) in fv:
                if k > i3 and cc[k] > top and ho[k] <= top and np.all(cc[i3 + 1:k] <= top) \
                        and (cc[k] - ho[k]) >= CUERPO * PIP \
                        and (cc[k] - ho[k]) >= FUERZA * (np.mean(np.abs(cc[max(0, k - 10):k] - ho[max(0, k - 10):k])) + 1e-12):
                    cand = (int(end[k]), float(cc[k]), tf)
                    if best is None or cand[0] < best[0]:
                        best = cand
                    break
            if best is not None and best[0] <= int(end[k]): break   # ya hay uno más temprano en este TF
    return best


def operar(s, zlo, zhi, tz, iz):
    """Toque + primer iFVG. Devuelve fila o None."""
    D = vt(M15, s); l, c, end = D["l"], D["c"], D["end"]
    j0 = int(np.searchsorted(T, end[iz]))          # índice en 1m desde el cierre de la vela M15 que forma la zona
    if j0 >= len(T): return None
    ttoque_idx = None; fin = int(np.searchsorted(T, tz + ESPERA))
    # toque: primer minuto tras formarse la zona en que el mínimo transformado entra en la zona
    lm = m1["l"] if s == 1 else -m1["h"]; cm = m1["c"] if s == 1 else -m1["c"]
    for j in range(j0, min(fin, len(T))):
        if cm[j] < zlo - 0 and lm[j] <= zhi:    # cierra por debajo de la zona: invalidada (no usar)
            return None
        if lm[j] <= zhi:
            ttoque_idx = j; break
    if ttoque_idx is None: return None
    ttoque = int(T[ttoque_idx])
    # invalidación posterior al toque no se controla aquí: el iFVG debe formarse dentro del tiempo de vida
    ifv = primer_ifvg(s, zlo, zhi, ttoque_idx, ttoque)
    if ifv is None: return None
    t_ent, entrada_t, tf = ifv
    ient = int(np.searchsorted(T, t_ent))
    if ient >= len(T): return None
    lmh = lm[ttoque_idx:ient + 1]
    sl_v = lmh.min() - BUFP
    entrada = entrada_t
    riesgo = entrada - sl_v
    if not (RMIN * PIP <= riesgo <= RMAX * PIP): return None
    tp = entrada + RR * riesgo
    hm = hora_madrid(t_ent)
    if not (H0 <= hm.hour + hm.minute / 60 < H1): return None
    px, mo, tsal = _salida(m1, ient, s, s * entrada, s * sl_v, s * tp, t_ent + 12 * 3600)
    R = ((px - s * entrada) * s - COSTE) / riesgo
    return dict(t=t_ent, year=hm.year, dir=s, tf=tf, zlo=s * zlo, zhi=s * zhi, risk=riesgo / PIP,
                R=R, w=1 if mo == "TP" else 0, t_sal=int(tsal), hora=hm.hour + hm.minute / 60,
                entrada=s * entrada, sl=s * sl_v, tp=s * tp, ttoque=ttoque, zlo_p=zlo, zhi_p=zhi)


def main(out):
    rows = []
    for s in (1, -1):
        for (zlo, zhi, tz, iz) in zonas_fvg15(s):
            r = operar(s, zlo, zhi, tz, iz)
            if r is not None: rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values("t").reset_index(drop=True)
        # una operación abierta a la vez: descarta señales que entran antes de que termine la anterior
        keep = []; libre = 0
        for i, r in df.iterrows():
            if r.t >= libre:
                keep.append(i); libre = r.t_sal
        df = df.loc[keep].reset_index(drop=True)
    df.to_pickle(out)
    print(len(df), "operaciones")


if __name__ == "__main__":
    main(sys.argv[1])
