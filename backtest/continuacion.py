"""Estrategia 'engañar a los retails': el precio toma liquidez y CONTINÚA.
1. Rompe un nivel (Asia/Londres/PDH-PDL/PWH-PWL) -> impulso. Fibo desde el origen del impulso hasta el extremo.
2. Retrocede por debajo del 50% del fibo hasta una zona HTF (FVG M15/M30 u OB M15) situada en ese descuento.
3. En LTF (M1/M3/M5), tras tocar la zona, se forma un FVG contrario que el precio invierte con cuerpo y fuerza -> entrada a favor del impulso.
4. Stop bajo el mínimo del retroceso; objetivo R fijo (mín 2R).
Uso: python3 -I continuacion.py <salida.pkl>
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motor import *
from motor import _salida, _grupos, _previo
import numpy as np, pandas as pd
PIP = 1e-4
IMP = float(os.environ.get('IMP', 8)); VENT = float(os.environ.get('VENT', 180))
m1 = cargar("EURUSD"); T = m1["t"]
lim_d, hl_d = _grupos(m1, False); lim_s, hl_s = _grupos(m1, True)
HTF = {}
for k in (15, 30):
    d = remuestrear(m1, k); HTF[k] = d
LTF = {}
for k in (1, 3, 5):
    d = remuestrear(m1, k); d.setdefault("end", d["t"] + 60); LTF[k] = d

def vista(s):
    return dict(o=s * m1["o"], h=(m1["h"] if s == 1 else -m1["l"]), l=(m1["l"] if s == 1 else -m1["h"]), c=s * m1["c"])

def vista_tf(d, s):
    return dict(t=d["t"], end=d["end"], o=s * d["o"], c=s * d["c"],
                h=(d["h"] if s == 1 else -d["l"]), l=(d["l"] if s == 1 else -d["h"]))

def zonas(htf_v, tag, t0, t1, mid):
    """Zonas HTF alcistas (en la vista) creadas entre t0 y t1 cuyo borde bajo está por debajo de mid. Devuelve [(lo, hi, tag)]"""
    t, end, o, h, l, c = htf_v["t"], htf_v["end"], htf_v["o"], htf_v["h"], htf_v["l"], htf_v["c"]
    i0, i1 = np.searchsorted(t, t0), np.searchsorted(end, t1, side="right")
    out = []
    for i in range(max(i0, 2), i1):
        if l[i] > h[i - 2]:
            lo, hi = h[i - 2], l[i]
            if lo < mid and min(hi, mid) - lo >= 3 * PIP: out.append((lo, min(hi, mid), tag + "fvg"))
        if i + 1 < i1 and c[i] < o[i] and c[i + 1] > h[i] and l[i] < mid and min(h[i], mid) - l[i] >= 3 * PIP:
            out.append((l[i], min(h[i], mid), tag + "ob"))
    return out

def evaluar(s, kb, nivel, tf, LB, imp_min, fuerza, rows):
    V = vista(s); h, l, c, o = V["h"], V["l"], V["c"], V["o"]
    i_o0 = np.searchsorted(T, T[kb] - LB * 3600)
    if kb - i_o0 < 5: return
    io = i_o0 + int(np.argmin(l[i_o0:kb])); orig = l[io]
    seg = slice(kb, min(kb + 180, len(T)))
    Em = np.maximum.accumulate(h[seg]); mids = (orig + Em) / 2
    cond = (l[seg] <= mids) & ((Em - orig) >= imp_min * PIP)
    if not cond.any(): return
    jf = kb + int(np.argmax(cond)); E = Em[jf - kb]; mid = (orig + E) / 2
    if l[io:jf + 1].min() < orig: return
    zs = []
    for k, d in HTF.items():
        zs += zonas(vista_tf(d, s), f"M{k}", T[io] - k * 60, T[jf], mid)
    if not zs: return
    # primera zona que se toca tras el freeze
    mejor = None
    lim_j = min(jf + 360, len(T))
    for lo, hi, tag in zs:
        tocar = l[jf:lim_j] <= hi
        if tocar.any():
            jt = jf + int(np.argmax(tocar))
            if mejor is None or jt < mejor[0]: mejor = (jt, lo, hi, tag)
    if mejor is None: return
    jt, zlo, zhi, ztag = mejor
    if l[jt:jt + 1].min() < orig: return
    D = vista_tf(LTF[tf], s); t, end, ho, hh, ll, cc = D["t"], D["end"], D["o"], D["h"], D["l"], D["c"]
    ia = max(int(np.searchsorted(t, T[jt] - 3 * tf * 60)), 3)
    ib = int(np.searchsorted(end, T[jt] + VENT * 60, side="right"))
    fv = []
    for k in range(ia, min(ib, len(t))):
        if t[k] - t[k - 1] > tf * 60 * 3: continue
        if hh[k] < ll[k - 2] and t[k - 2] >= T[jt] - 3 * tf * 60: fv.append((k, ll[k - 2]))   # FVG bajista: techo = ll[k-2]
        if end[k] > T[jf] + 7 * 3600: break
        cuerpo = cc[k] - ho[k]
        media = np.mean(np.abs(cc[max(0, k - 10):k] - ho[max(0, k - 10):k])) + 1e-12
        for (i3, top) in fv:
            if k > i3 and cc[k] > top and ho[k] <= top and np.all(cc[i3 + 1:k] <= top) and cuerpo >= fuerza * media:
                ient = int(np.searchsorted(T, end[k]))
                if ient >= len(T): return
                if h[jt:ient].max() > E or l[jt:ient].min() < orig: return
                entrada = cc[k]; sl_v = l[jt:ient].min() - 0.2 * PIP
                riesgo = entrada - sl_v
                if not (1.0 * PIP <= riesgo <= 40 * PIP): return
                real = lambda x: s * x
                res = {}
                for R in (2.0, 3.0):
                    tp_v = entrada + R * riesgo
                    px, mo, ts = _salida(m1, ient, s, real(entrada), real(sl_v), real(tp_v), int(end[k]) + 8 * 3600)
                    res[R] = ((px - real(entrada)) * s - 0.3 * PIP) / (riesgo)
                    res[f"w{R}"] = 1 if mo == "TP" else 0
                    if R == 2.0: ts2 = int(ts)
                hm = hora_madrid(int(end[k])); hr = hm.hour + hm.minute / 60
                rows.append(dict(t=int(end[k]), year=int(np.datetime64(int(end[k]), 's').astype('datetime64[Y]').astype(int)) + 1970,
                    dir=s, tf=tf, LB=LB, imp=(E - orig) / PIP, risk=riesgo / PIP, zona=ztag, nivel=nivel, hora=hr,
                    prof=(E - zhi) / (E - orig), dist_E=(E - entrada) / riesgo, R2=res[2.0], w2=res["w2.0"], R3=res[3.0], w3=res["w3.0"],
                    x_io=int(T[io]), x_kb=int(T[kb]), x_jf=int(T[jf]), x_jt=int(T[jt]), x_E=s * E, x_orig=s * orig, x_zlo=s * (zlo if s == 1 else zhi), x_zhi=s * (zhi if s == 1 else zlo),
                    x_ent=s * entrada, x_sl=s * sl_v, x_tp=s * (entrada + 2 * riesgo), x_sal=ts2))
                return

def main(out):
    rows = []
    dias = np.unique(T // 86400)
    for dia in dias:
        base = int(dia) * 86400
        niv = {}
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
            up = np.flatnonzero((hh[1:] > nh) & (hh[:-1] <= nh))
            dn = np.flatnonzero((ll[1:] < nl) & (ll[:-1] >= nl))
            for s, idx in ((1, up), (-1, dn)):
                if len(idx) == 0: continue
                kb = j0 + 1 + int(idx[0])
                for tf in (1, 3, 5):
                    for LB in (3, 6):
                        evaluar(s, kb, nom, tf, LB, IMP, 1.0, rows)
    pd.DataFrame(rows).to_pickle(out); print(len(rows), "operaciones")

if __name__ == "__main__":
    main(sys.argv[1])
