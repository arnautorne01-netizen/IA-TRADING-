"""Estrategia construida con la bitácora de forex (EURUSD, Madrid).
1. Barrido de liquidez etiquetada (máx/mín de Asia, Londres, día anterior) con cierre de vuelta dentro (toma de liquidez).
2. El precio vuelve a un FVG u OB de 15m o más, en premium (cortos) o discount (largos) del rango de 24h.
3. iFVG de 1-5m con cierre de cuerpo (probar() de crt_estrategia). Stop más allá del barrido/zona, mínimo 4 pips.
4. Objetivo: liquidez opuesta más cercana (>=10 pips) o 2R fijo. Opcional: SMT con DXY.
Uso: PAR=EURUSD python3 -I bitacora_fx.py <salida.pkl> [PD=1] [SMT=0]"""
import sys, os, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import crt_estrategia as C
from motor import remuestrear, _MAD
import numpy as np, pandas as pd
PIP = 1e-4; T = C.T; m1 = C.m1
PD = int(os.environ.get("PD", 1)); SMT = int(os.environ.get("SMT", 0)); OBJMIN = float(os.environ.get("OBJMIN", 10))
M5 = remuestrear(m1, 5); H1 = remuestrear(m1, 60)
A = np.load("/tmp/claude-0/s/623078104602/scratchpad/dxy_c.npy"); TT, DX, EU = A[0].astype(np.int64), A[1], A[2]
def smt(ts, s, W=120):
    i = int(np.searchsorted(TT, ts))
    if i < 2 * W: return False
    if s == 1: return bool(EU[i-W:i+1].min() < EU[i-2*W:i-W].min() and not (DX[i-W:i+1].max() > DX[i-2*W:i-W].max()))
    return bool(EU[i-W:i+1].max() > EU[i-2*W:i-W].max() and not (DX[i-W:i+1].min() < DX[i-2*W:i-W].min()))
mad = lambda day, h: int((day + dt.timedelta(hours=h)).timestamp())
rows = []
d0 = dt.datetime.fromtimestamp(int(T[0]), _MAD).replace(hour=0, minute=0, second=0, microsecond=0) + dt.timedelta(days=2)
while int(d0.timestamp()) < int(T[-1]) - 86400:
    if d0.weekday() >= 5: d0 += dt.timedelta(days=1); continue
    dayp = d0 - dt.timedelta(days=1)
    lv = {}
    def rng(a, b):
        i, j = np.searchsorted(M5["t"], [a, b]);
        return (M5["h"][i:j].max(), M5["l"][i:j].min()) if j > i else None
    for nom, (a, b) in {"Asia": (2, 5), "Londres": (8, 11)}.items():
        r = rng(mad(d0, a), mad(d0, b))
        if r: lv[nom] = r
    r = rng(mad(dayp, 0), mad(dayp, 24)); lv["PD"] = r if r else None
    lv = {k: v for k, v in lv.items() if v}
    usados = set()
    for (ta, tb) in ((8, 11), (13, 16)):
        A0, B0 = np.searchsorted(M5["t"], [mad(d0, ta), mad(d0, tb)])
        for i in range(A0, B0):
            for nom, (H, L) in lv.items():
                for s in (1, -1):
                    key = (nom, s)
                    if key in usados: continue
                    if s == -1 and M5["h"][i] > H and M5["c"][i] < H:      # barre el máximo y vuelve dentro
                        niv = H; usados.add(key)
                    elif s == 1 and M5["l"][i] < L and M5["c"][i] > L:
                        niv = L; usados.add(key)
                    else: continue
                    tsw = int(M5["t"][i]); h1 = np.searchsorted(H1["t"], tsw - 86400); h2 = np.searchsorted(H1["t"], tsw)
                    rh, rl = H1["h"][h1:h2].max(), H1["l"][h1:h2].min(); mid = (rh + rl) / 2
                    opp = [v for (hh, ll) in lv.values() for v in (hh, ll)]
                    if s == 1: objs = sorted([v for v in opp if v > niv + OBJMIN * PIP])
                    else: objs = sorted([v for v in opp if v < niv - OBJMIN * PIP], reverse=True)
                    if not objs: continue
                    obj_p = objs[0]; obj_v = obj_p if s == 1 else -obj_p
                    j0 = int(np.searchsorted(T, tsw)); j1 = int(np.searchsorted(T, tsw + 6 * 3600))
                    h = m1["h"] if s == 1 else -m1["l"]; l = m1["l"] if s == 1 else -m1["h"]
                    for zlo, zhi, tag, zend in C.zonas(s, tsw - 24 * 3600, tsw):
                        try: tf = int(tag.split("M")[-1].replace("4H", "240"))
                        except: continue
                        if tf < 15: continue
                        zmid_p = s * (zlo + zhi) / 2
                        if PD and not ((zmid_p > mid) if s == -1 else (zmid_p < mid)): continue
                        if zend < tsw - 6 * 3600: continue
                        t_ok = np.flatnonzero(l[j0:j1] <= zhi)
                        if not len(t_ok): continue
                        jt = j0 + int(t_ok[0])
                        if SMT and not smt(tsw, s): continue
                        dist = (obj_v - zhi) / PIP
                        n0 = len(rows)
                        C.probar(s, tsw, jt, zlo, zhi, tag, dist, obj_v, 0, rows, j1)
                        if len(rows) > n0:
                            rows[-1].update(nivel=nom, pd_ok=bool(PD), smt=smt(tsw, s), sweep_t=tsw, objetivo=obj_p)
                        break
    d0 += dt.timedelta(days=1)
df = pd.DataFrame(rows)
if len(df): df = df.sort_values("t").drop_duplicates(["t", "dir", "tf"])
df.to_pickle(sys.argv[1]); print(len(df), "operaciones")
