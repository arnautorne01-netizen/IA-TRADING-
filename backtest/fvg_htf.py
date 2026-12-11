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
RMIN = float(E("RMIN", 1)); RMAX = float(E("RMAX", 40)); BUFP = 0.2 * PIP; SLMODE = E("SLMODE", "vela"); SLBUF = float(E("SLBUF", 0.5))
TFS = tuple(int(x) for x in E("TF", "3").split(","))
POS = E("POS", "fuera")              # fuera = el FVG de LTF que se invierte está por encima del FVG alcista (por debajo del bajista); dentro = solapado con la zona
PRE = float(E("PRE", 120))           # minutos antes del toque en los que puede haberse formado el FVG de LTF (en la llegada a la zona)
TMAX = float(E("TMAX", 45))          # minutos máximos entre el toque de la zona y la entrada
LIQ = int(E("LIQ", 1))               # 1 = el FVG solo vale si antes hubo toma de liquidez (sesión, día anterior o semana anterior)
LIQH = float(E("LIQH", 4))           # horas antes del FVG en las que se busca la toma de liquidez

m1 = cargar(PAR); T = m1["t"]
HTF = {}
for k in HTFS:
    D = dict(remuestrear(m1, k)); D.setdefault("end", D["t"] + k * 60); HTF[k] = D
LTF = {}
for k in TFS:
    D = dict(remuestrear(m1, k)); D.setdefault("end", D["t"] + k * 60); LTF[k] = D


# ---- niveles de liquidez: sesiones (Madrid), día anterior y semana anterior (día de forex: 17:00 Nueva York) ----
_ts = pd.to_datetime(T, unit="s", utc=True)
_mad = _ts.tz_convert("Europe/Madrid"); _hm = _mad.hour.values + _mad.minute.values / 60.0; _dm = _mad.normalize()
_ny = _ts.tz_convert("America/New_York") + pd.Timedelta(hours=7)
_dia = _ny.normalize().tz_localize(None); _iso = _ny.isocalendar(); _sem = (_iso.year.values * 100 + _iso.week.values)
NIV = []                                  # (t_creado, alto, bajo, nombre)
_g = pd.DataFrame(dict(t=T, h=m1["h"], l=m1["l"], dm=_dm, hm=_hm, dia=_dia, sem=_sem))
for nom, (a, b) in {"Asia": (2, 5), "Londres": (8, 11), "NY": (13, 16)}.items():
    x = _g[(_g.hm >= a) & (_g.hm < b)].groupby("dm").agg(t=("t", "max"), h=("h", "max"), l=("l", "min"))
    NIV += [(int(r.t) + 60, r.h, r.l, nom) for r in x.itertuples()]
for col, nom in (("dia", "PD"), ("sem", "PW")):
    x = _g.groupby(col).agg(t=("t", "max"), h=("h", "max"), l=("l", "min"))
    NIV += [(int(r.t) + 60, r.h, r.l, nom) for r in x.itertuples()]
NIV.sort(); NIV_T = np.array([n[0] for n in NIV])


def toma_liquidez(s, tz):
    """¿Hubo barrido de un nivel (bajo para largos, alto para cortos) en las LIQH horas antes de tz? Devuelve el nombre o None."""
    w0 = tz - LIQH * 3600
    i1 = int(np.searchsorted(NIV_T, tz)); i0 = int(np.searchsorted(NIV_T, tz - 8 * 86400))
    vistos = set()
    for i in range(i1 - 1, i0 - 1, -1):
        tc, hi, lo, nom = NIV[i]
        if nom in vistos: continue                      # solo el nivel más reciente de cada tipo
        if nom in ("Asia", "Londres", "NY") and tc < tz - 24 * 3600: continue
        vistos.add(nom)
        a = int(np.searchsorted(T, max(tc, w0))); b = int(np.searchsorted(T, tz))
        if b <= a: continue
        if s == 1 and m1["l"][a:b].min() < lo: return nom
        if s == -1 and m1["h"][a:b].max() > hi: return nom
    return None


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
        ia = max(int(np.searchsorted(t, ttoque - (PRE * 60 if POS == "fuera" else 3 * tf * 60))), 3)
        ib = int(np.searchsorted(end, ttoque + TMAX * 60, side="right")); fv = []
        for k in range(ia, min(ib, len(t))):
            if best is not None and int(end[k]) >= best[0]: break
            if t[k] - t[k - 1] > tf * 60 * 3: continue
            if POS == "ultimo":                                      # el FVG de la última pierna hacia la zona (dentro o por fuera del lado cercano); solo cuenta el más reciente
                ok = hh[k] < ll[k - 2] and (ll[k - 2] - hh[k]) >= FVGMIN * PIP and hh[k] >= zlo and t[k - 2] >= ttoque - PRE * 60
                if ok: fv = []
            elif POS == "fuera":
                ok = hh[k] < ll[k - 2] and (ll[k - 2] - hh[k]) >= FVGMIN * PIP and hh[k] >= zhi and t[k] <= ttoque + TMAX * 60
            else:
                ok = hh[k] < ll[k - 2] and t[k - 2] >= ttoque - tf * 60 and (ll[k - 2] - hh[k]) >= FVGMIN * PIP \
                    and hh[k] <= zhi + 2 * PIP and ll[k - 2] >= zlo - 2 * PIP
            if ok:
                fv.append((k, ll[k - 2], hh[k], int(t[k - 2])))
            hit = False
            for (i3, top, fbot, ft) in fv:
                if k > i3 and end[k] > ttoque and cc[k] > top and ho[k] <= top and np.all(cc[i3 + 1:k] <= top) \
                        and (cc[k] - ho[k]) >= CUERPO * PIP \
                        and (cc[k] - ho[k]) >= FUERZA * (np.mean(np.abs(cc[max(0, k - 10):k] - ho[max(0, k - 10):k])) + 1e-12):
                    best = (int(end[k]), float(cc[k]), tf, float(ll[k]), float(ll[i3 - 2:k + 1].min()), float(top), float(fbot), ft)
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
    t_ent, entrada, tf, low_vela, low_ifvg, ftop, fbot, ft = ifv
    ient = int(np.searchsorted(T, t_ent))
    if ient >= len(T) - 2: return None
    if lm[jt:ient].min() < zlo: return None                         # la reacción debe ocurrir dentro del vacío (sin atravesarlo)
    if SLMODE == "vela": sl_v = low_vela - BUFP
    elif SLMODE == "ifvg": sl_v = low_ifvg - BUFP
    elif SLMODE == "fvg": sl_v = fbot - SLBUF * PIP                  # stop al otro lado del FVG invertido: si el precio vuelve a esa zona, la idea ya no vale
    else: sl_v = lm[jt:ient].min() - BUFP
    riesgo = entrada - sl_v
    if not (RMIN * PIP <= riesgo <= RMAX * PIP): return None
    tp = entrada + RR * riesgo
    px, mo, tsal = _salida(m1, ient, s, s * entrada, s * sl_v, s * tp, t_ent + 12 * 3600)
    hm = hora_madrid(t_ent)
    return dict(t=t_ent, year=hm.year, dir=s, tf=tf, htf=ktf, risk=riesgo / PIP, R=((px - s * entrada) * s - COSTE) / riesgo,
                w=1 if mo == "TP" else 0, t_sal=int(tsal), hora=hm.hour + hm.minute / 60,
                entrada=s * entrada, sl=s * sl_v, tp=s * tp, ttoque=int(T[jt]), zlo=s * zlo, zhi=s * zhi, f_a=s * ftop, f_b=s * fbot, f_t=ft)


def main(out):
    rows = []
    for s in (1, -1):
        for (zlo, zhi, tz, k) in zonas(s):
            liq = toma_liquidez(s, tz) if LIQ else "-"
            if not liq: continue
            r = operar(s, zlo, zhi, tz, k)
            if r: r["liq"] = liq; rows.append(r)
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
