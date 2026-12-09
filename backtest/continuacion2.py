"""Continuación tras toma de liquidez, versión simple:
1. El precio rompe un nivel (Asia/Londres/PDH-PDL/PWH-PWL).
2. Retrocede un poco hasta un FVG (a favor del impulso) de M5, M15 o superior.
3. Al llegar, en LTF (M1/M3/M5) se forma un FVG contrario y el precio lo invierte con cuerpo -> entrada a favor.
4. Stop bajo el mínimo del retroceso; objetivos 0.5R, 1R y 2R.
Uso: python3 -I continuacion2.py <salida.pkl>
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motor import *
from motor import _salida, _grupos, _previo
import numpy as np, pandas as pd
PIP = 1e-4
m1 = cargar("EURUSD"); T = m1["t"]
lim_d, hl_d = _grupos(m1, False); lim_s, hl_s = _grupos(m1, True)
HTFS = tuple(int(x) for x in os.environ.get('HTFS', '5,15,30,60').split(','))
HTF = {k: remuestrear(m1, k) for k in HTFS}
for k, d in HTF.items(): d.setdefault("end", d["t"] + 60)
LTF = {k: remuestrear(m1, k) for k in (1, 2, 3, 4, 5)}
for k, d in LTF.items(): d.setdefault("end", d["t"] + 60)
COSTE = 0.3 * PIP

def vt(d, s):
    return dict(t=d["t"], end=d["end"], o=s * d["o"], c=s * d["c"], h=(d["h"] if s == 1 else -d["l"]), l=(d["l"] if s == 1 else -d["h"]))

def evaluar(s, kb, nivel, tf, rows):
    h = m1["h"] if s == 1 else -m1["l"]; l = m1["l"] if s == 1 else -m1["h"]
    lim = min(kb + 240, len(T))
    Em = np.maximum.accumulate(h[kb:lim])
    # zonas: FVG alcistas (en la vista) formados entre 90 min antes de la rotura y ahora
    mejor = None
    for k in HTFS:
        D = vt(HTF[k], s); t, end, hh, ll = D["t"], D["end"], D["h"], D["l"]
        i0 = int(np.searchsorted(t, T[kb] - 5400)); i1 = int(np.searchsorted(end, T[lim - 1], side="right"))
        for i in range(max(i0, 2), i1):
            if ll[i] > hh[i - 2]:
                zlo, zhi = hh[i - 2], ll[i]; te = end[i]
                if zhi - zlo < 1.0 * PIP: continue
                j0 = max(kb, int(np.searchsorted(T, te)))
                if j0 >= lim: continue
                tocar = l[j0:lim] <= zhi
                if not tocar.any(): continue
                jt = j0 + int(np.argmax(tocar))
                # debe haber retrocedido desde el máximo (al menos 3 pips por encima de la zona)
                if Em[jt - kb] - zhi < 3 * PIP: continue
                if mejor is None or jt < mejor[0]: mejor = (jt, zlo, zhi, f"M{k}")
    if mejor is None: return
    jt, zlo, zhi, ztag = mejor
    E = Em[jt - kb]
    D = vt(LTF[tf], s); t, end, ho, hh, ll, cc = D["t"], D["end"], D["o"], D["h"], D["l"], D["c"]
    ia = max(int(np.searchsorted(t, T[jt] - 3 * tf * 60)), 3)
    ib = int(np.searchsorted(end, T[jt] + 90 * 60, side="right"))
    fv = []
    for k in range(ia, min(ib, len(t))):
        if t[k] - t[k - 1] > tf * 60 * 3: continue
        if hh[k] < ll[k - 2] and t[k - 2] >= T[jt] - 3 * tf * 60: fv.append((k, ll[k - 2]))
        for (i3, top) in fv:
            if k > i3 and cc[k] > top and ho[k] <= top and np.all(cc[i3 + 1:k] <= top):
                ient = int(np.searchsorted(T, end[k]))
                if ient >= len(T): return
                if h[jt:ient].max() > E: return
                entrada = cc[k]; sl_v = l[jt:ient].min() - 0.2 * PIP
                riesgo = entrada - sl_v
                if not (1.0 * PIP <= riesgo <= 40 * PIP): return
                row = dict(t=int(end[k]), year=int(np.datetime64(int(end[k]), 's').astype('datetime64[Y]').astype(int)) + 1970,
                           dir=s, tf=tf, risk=riesgo / PIP, zona=ztag, nivel=nivel, imp=(E - zlo) / PIP,
                           x_kb=int(T[kb]), x_jt=int(T[jt]), x_E=s * E, x_zlo=s * (zlo if s == 1 else zhi), x_zhi=s * (zhi if s == 1 else zlo),
                           x_ent=s * entrada, x_sl=s * sl_v)
                for R in (0.5, 1.0, 2.0):
                    tp_v = entrada + R * riesgo
                    px, mo, ts = _salida(m1, ient, s, s * entrada, s * sl_v, s * tp_v, int(end[k]) + 8 * 3600)
                    row[f"R{R}"] = ((px - s * entrada) * s - COSTE) / riesgo; row[f"w{R}"] = 1 if mo == "TP" else 0; row[f"s{R}"] = int(ts); row[f"tp{R}"] = s * tp_v
                hm = hora_madrid(int(end[k])); row["hora"] = hm.hour + hm.minute / 60
                rows.append(row); return

def main(out):
    rows = []
    for dia in np.unique(T // 86400):
        base = int(dia) * 86400; niv = {}
        a, b = np.searchsorted(T, [base, base + 6 * 3600])
        if b - a > 60: niv["Asia"] = (m1["h"][a:b].max(), m1["l"][a:b].min(), base + 6 * 3600)
        a, b = np.searchsorted(T, [base + 7 * 3600, base + 11 * 3600])
        if b - a > 60: niv["Londres"] = (m1["h"][a:b].max(), m1["l"][a:b].min(), base + 11 * 3600)
        r = _previo(lim_d, hl_d, base + 6 * 3600, 3)
        if r is not None: niv["PD"] = (r[0], r[1], base + 6 * 3600)
        r = _previo(lim_s, hl_s, base + 6 * 3600, 1)
        if r is not None: niv["PW"] = (r[0], r[1], base + 6 * 3600)
        for nom, (nh, nl, tk) in niv.items():
            j0, j1 = np.searchsorted(T, [max(tk, base + 6 * 3600), base + 15 * 3600])
            if j1 - j0 < 5: continue
            hh, ll = m1["h"][j0:j1], m1["l"][j0:j1]
            up = np.flatnonzero((hh[1:] > nh) & (hh[:-1] <= nh)); dn = np.flatnonzero((ll[1:] < nl) & (ll[:-1] >= nl))
            for s, idx in ((1, up), (-1, dn)):
                if len(idx) == 0: continue
                kb = j0 + 1 + int(idx[0])
                for tf in (1, 2, 3, 4, 5): evaluar(s, kb, nom, tf, rows)
    pd.DataFrame(rows).to_pickle(out); print(len(rows), "operaciones")

if __name__ == "__main__":
    main(sys.argv[1])
