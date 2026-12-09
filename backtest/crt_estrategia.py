"""CRT + FVG/OB HTF + iFVG LTF.
1. CRT de 3h o más: la vela 2 supera el máx (o mín) de la vela 1 y cierra dentro; objetivo = lado contrario de la vela 1. Vive hasta que el precio supera el objetivo
   o una vela cierra fuera del rango.
2. Con el precio a menos de DMAX pips del objetivo, toca un FVG u OB (a favor del CRT) de M5 o superior.
3. En LTF aparece un iFVG (FVG contrario invertido con cuerpo) -> entrada hacia el objetivo del CRT.
4. Stop bajo/sobre el extremo del retroceso; objetivos 0.5R, 1R, 2R y el propio objetivo del CRT.
Uso: python3 -I crt_estrategia.py <salida.pkl>
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from motor import *
from motor import _salida, _grupos, _MAD
import numpy as np, pandas as pd
PIP = 1e-4; COSTE = 0.3 * PIP
DMAX = float(os.environ.get("DMAX", 30)); DMIN = 3.0
PROG = float(os.environ.get('PROG', 5))
CONF = int(os.environ.get('CONF', 0))          # 1 = solo zonas en confluencia (dos zonas de distinta temporalidad/tipo que se solapan, p. ej. fvg5+15, ob5+ob15)
FUERZA = float(os.environ.get('FUERZA', 0))    # cuerpo de la vela que rompe el iFVG >= FUERZA x cuerpo medio de las 10 anteriores
PAR = os.environ.get("PAR", "EURUSD"); m1 = cargar(PAR); T = m1["t"]
CRTH = tuple(int(x) for x in os.environ.get("CRTH", "3,4,6,8,12,24").split(","))
ZLOOK = float(os.environ.get('ZLOOK', 24))
CUERPO = float(os.environ.get('CUERPO', 0))    # cuerpo mínimo (pips) de la vela que rompe el iFVG
FVGMIN = float(os.environ.get('FVGMIN', 0))    # tamaño mínimo (pips) del FVG que se invierte
ZCERCA = float(os.environ.get('ZCERCA', 8))    # distancia máxima (pips) entre la entrada y el borde de la zona
IFZ = int(os.environ.get('IFZ', 1))            # 1 = el FVG invertido debe formarse EN la zona (tras el toque) y solaparse con ella
NOCRT = int(os.environ.get('NOCRT', 0))        # 1 = sin objetivo CRT: zona (FVG/OB) + iFVG en la ventana de Londres, dos direcciones
TMAX = float(os.environ.get('TMAX', 45))        # minutos máximos entre el toque de la zona y la entrada (reacción rápida)
RMIN = float(os.environ.get('RMIN', 1.0))        # stop mínimo en pips
ZMAX = float(os.environ.get('ZMAX', 99))       # anchura máxima (pips) de la zona
lim_d, _hl = _grupos(m1, False)         # el día de forex empieza a las 17:00 de Nueva York

def remuestrear_ny(d, k):
    """Velas de k horas ancladas a las 17:00 de Nueva York (como en TradingView para forex)."""
    gd = np.searchsorted(lim_d, d["t"], side="right") - 1
    key = gd * 100 + ((d["t"] - lim_d[gd]) // (k * 3600)).astype(np.int64)
    ini = np.r_[0, np.flatnonzero(np.diff(key)) + 1]; fin = np.r_[ini[1:], len(key)]
    return {"t": d["t"][ini], "o": d["o"][ini], "h": np.maximum.reduceat(d["h"], ini), "l": np.minimum.reduceat(d["l"], ini),
            "c": d["c"][fin - 1], "end": np.minimum(d["t"][fin - 1] + 60, d["t"][ini] + k * 3600)}

CRT = {k: remuestrear_ny(m1, k) for k in CRTH}   # 24h = vela diaria (17:00 NY)
HTFS = (5, 15, 30, 60)
OBTFS = (1, 3, 5, 15, 30, 60)
HTF = {k: remuestrear(m1, k) for k in OBTFS}
LTF = {k: remuestrear(m1, k) for k in (1, 3, 5)}
for D in (*CRT.values(), *HTF.values(), *LTF.values()): D.setdefault("end", D["t"] + 60)

def vt(d, s):
    return dict(t=d["t"], end=d["end"], o=s * d["o"], c=s * d["c"], h=(d["h"] if s == 1 else -d["l"]), l=(d["l"] if s == 1 else -d["h"]))

def zonas(s, t0, t1):
    out = []
    for k in OBTFS:
        D = vt(HTF[k], s); t, end, o, h, l, c = D["t"], D["end"], D["o"], D["h"], D["l"], D["c"]
        i0 = int(np.searchsorted(end, t0)); i1 = int(np.searchsorted(end, t1, side="right"))
        for i in range(max(i0, 2), i1):
            if k in HTFS and l[i] > h[i - 2] and l[i] - h[i - 2] >= 1.0 * PIP: out.append((h[i - 2], l[i], f"FVG M{k}", end[i]))
            if i + 1 < i1 and c[i] < o[i] and c[i + 1] > h[i] and h[i] - l[i] >= 1.0 * PIP: out.append((l[i], h[i], f"OB M{k}", end[i + 1]))
    return out

def trade(s, ts, tend, objetivo, kcrt, rows):
    h = m1["h"] if s == 1 else -m1["l"]; l = m1["l"] if s == 1 else -m1["h"]
    j0 = int(np.searchsorted(T, ts)); j1 = int(np.searchsorted(T, tend))
    if j1 - j0 < 10: return
    cands = []
    Emx = np.maximum.accumulate(h[j0:j1])
    for zlo, zhi, tag, zend in zonas(s, ts - ZLOOK * 3600, tend):
        ja = max(j0, int(np.searchsorted(T, zend)))
        if ja >= j1: continue
        tocar = l[ja:j1] <= zhi
        if not tocar.any(): continue
        jt = ja + int(np.argmax(tocar))
        dist = (objetivo - zhi) / PIP
        if Emx[jt - j0] - zhi < PROG * PIP: continue      # el precio iba hacia el CRT y retrocede hasta la zona
        if not NOCRT and not (DMIN <= dist <= DMAX): continue
        cands.append((jt, zlo, zhi, tag, dist, ja))
    if CONF:
        comb = []
        for a in range(len(cands)):
            for b in range(a + 1, len(cands)):
                A, B = cands[a], cands[b]
                if A[3] == B[3]: continue
                lo, hi = max(A[1], B[1]), min(A[2], B[2])
                if hi - lo < 1.0 * PIP: continue
                ja = max(A[5], B[5]); tocar = l[ja:j1] <= hi
                if not tocar.any(): continue
                jt = ja + int(np.argmax(tocar))
                if Emx[jt - j0] - hi < PROG * PIP: continue
                comb.append((jt, lo, hi, A[3] + "+" + B[3], (objetivo - hi) / PIP, ja))
        cands = comb
    cands.sort(key=lambda x: x[0])
    for (jt, zlo, zhi, tag, dist, _ja) in cands:
        n0 = len(rows)
        probar(s, ts, jt, zlo, zhi, tag, dist, objetivo, kcrt, rows, j1)
        if len(rows) > n0: break

def probar(s, ts, jt, zlo, zhi, tag, dist, objetivo, kcrt, rows, j1):
    h = m1["h"] if s == 1 else -m1["l"]; l = m1["l"] if s == 1 else -m1["h"]
    for tf in (1, 3, 5):
        D = vt(LTF[tf], s); t, end, ho, hh, ll, cc = D["t"], D["end"], D["o"], D["h"], D["l"], D["c"]
        ia = max(int(np.searchsorted(t, T[jt] - 3 * tf * 60)), 3); ib = int(np.searchsorted(end, T[jt] + TMAX * 60, side="right"))
        fv = []
        for k in range(ia, min(ib, len(t))):
            if t[k] - t[k - 1] > tf * 60 * 3: continue
            if hh[k] < ll[k - 2] and t[k - 2] >= T[jt] - 3 * tf * 60 and (ll[k - 2] - hh[k]) >= FVGMIN * PIP and (not IFZ or (t[k - 2] >= T[jt] - tf * 60 and hh[k] <= zhi + 2 * PIP and ll[k - 2] >= zlo - 2 * PIP)): fv.append((k, ll[k - 2], hh[k], t[k - 2]))
            hecho = False
            for (i3, top, fbot, ft) in fv:
                if k > i3 and cc[k] > top and ho[k] <= top and np.all(cc[i3 + 1:k] <= top) and (cc[k] - ho[k]) >= CUERPO * PIP and (cc[k] - ho[k]) >= FUERZA * (np.mean(np.abs(cc[max(0, k - 10):k] - ho[max(0, k - 10):k])) + 1e-12):
                    ient = int(np.searchsorted(T, end[k]))
                    if ient >= j1: break
                    if np.any(cc[ia:k + 1] < zlo) and (cc[ia:k + 1] < zlo).any(): break   # la zona se rompió (cierre al otro lado)
                    if abs(cc[k] - zhi) > ZCERCA * PIP or (zhi - zlo) > ZMAX * PIP: break                                       # la entrada debe estar junto a la zona
                    entrada = cc[k]; sl_v = l[jt:ient].min() - 0.2 * PIP; riesgo = entrada - sl_v
                    if not (RMIN * PIP <= riesgo <= 40 * PIP) or objetivo <= entrada: break
                    row = dict(t=int(end[k]), year=int(np.datetime64(int(end[k]), 's').astype('datetime64[Y]').astype(int)) + 1970, dir=s, tf=tf,
                               crt=kcrt, zona=tag, dist=dist, risk=riesgo / PIP, rr_crt=(objetivo - entrada) / riesgo,
                               x_ts=int(ts), x_jt=int(T[jt]), x_zlo=s * (zlo if s == 1 else zhi), x_zhi=s * (zhi if s == 1 else zlo),
                               x_obj=s * objetivo, x_fh=s * (top if s == 1 else fbot), x_fl=s * (fbot if s == 1 else top), x_ft=int(ft), x_kt=int(t[k]), x_ent=s * entrada, x_sl=s * sl_v)
                    for R in (0.5, 1.0, 2.0, "crt"):
                        rr = (objetivo - entrada) / riesgo if R == "crt" else R
                        tp_v = entrada + rr * riesgo
                        px, mo, tsal = _salida(m1, ient, s, s * entrada, s * sl_v, s * tp_v, int(end[k]) + 12 * 3600)
                        row[f"R{R}"] = ((px - s * entrada) * s - COSTE) / riesgo; row[f"w{R}"] = 1 if mo == "TP" else 0; row[f"s{R}"] = int(tsal)
                    row["x_tp2"] = s * (entrada + 2 * riesgo)
                    hm = hora_madrid(int(end[k])); row["hora"] = hm.hour + hm.minute / 60
                    rows.append(row); hecho = True; break
            if hecho: break

def main_nocrt(out):
    import datetime as dt
    rows = []
    d0 = dt.datetime.fromtimestamp(int(T[0]), _MAD).replace(hour=0, minute=0, second=0, microsecond=0)
    while int(d0.timestamp()) < int(T[-1]):
        if d0.weekday() < 5:
            ts = int(d0.replace(hour=3).timestamp()); tend = int(d0.replace(hour=11).timestamp())
            for s in (1, -1): trade(s, ts, tend, 1e9 if s == 1 else 1e9, 0, rows)
        d0 += dt.timedelta(days=1)
    df = pd.DataFrame(rows)
    if len(df): df = df.sort_values(["t", "tf"]).drop_duplicates(["t", "dir", "tf"])
    df.to_pickle(out); print(len(df), "operaciones sin CRT")

def main(out):
    if NOCRT: return main_nocrt(out)
    rows = []
    for kc, D in CRT.items():
        t, end, o, h, l, c = D["t"], D["end"], D["o"], D["h"], D["l"], D["c"]
        n = len(t)
        for i1 in range(1, n - 2):                            # i1 = vela 1; la vela 2 es la primera que supera su máximo o mínimo (puede haber velas interiores entre medias)
            if t[i1 + 1] - t[i1] > kc * 3600 * 2: continue
            hi1, lo1 = h[i1], l[i1]
            i = None
            for q in range(i1 + 1, min(i1 + 1 + 40, n)):
                if h[q] > hi1 or l[q] < lo1: i = q; break
                if not (lo1 < c[q] < hi1): break
            if i is None or i >= n - 1: continue
            up_sweep = h[i] > hi1; dn_sweep = l[i] < lo1
            if up_sweep == dn_sweep or not (lo1 < c[i] < hi1): continue    # barre los dos lados: se ignora; debe cerrar DENTRO (no en el extremo)
            s = 1 if dn_sweep else -1                      # barrió el mínimo -> objetivo el máximo de la vela 1
            objetivo_v = hi1 if s == 1 else -lo1             # objetivo en la "vista" (siempre hacia arriba)
            ts = end[i]
            tend = ts + max(24, 2 * kc) * 3600
            for q in range(i + 1, min(i + 1 + max(24 // kc, 1) + 2, n)):
                if c[q] > hi1 or c[q] < lo1: tend = min(tend, end[q]); break
            ja = int(np.searchsorted(T, ts)); jb = int(np.searchsorted(T, tend))
            if jb - ja < 10: continue
            hv = m1["h"][ja:jb] if s == 1 else -m1["l"][ja:jb]
            ok = hv >= objetivo_v
            if ok.any(): tend = min(tend, int(T[ja + int(np.argmax(ok))]))
            trade(s, ts, tend, objetivo_v, kc, rows)
    df = pd.DataFrame(rows)
    if len(df): df = df.sort_values(["t", "tf"]).drop_duplicates(["t", "dir", "tf"])
    df.to_pickle(out); print(len(df), "operaciones")

if __name__ == "__main__":
    main(sys.argv[1])
