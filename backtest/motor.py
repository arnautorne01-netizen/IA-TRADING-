"""Motor de backtesting: barrido de liquidez de sesión + iFVG en M1/M3/M5.

Reglas (todo configurable en `Cfg`):
  1. Cada sesión de "trade" mira el rango de la sesión anterior (p. ej. Asia -> opera Londres; Londres -> opera NY).
  2. Barrido: el precio supera el máximo (o el mínimo) de ese rango.
  3. iFVG: tras el barrido de un máximo aparece un FVG alcista; cuando una vela CIERRA por debajo de él, se invierte -> venta
     (al revés para el mínimo). Entrada = cierre de la vela que invierte.
  4. Stop = extremo del barrido (+ margen). Objetivo: R fijo, "liq" (el otro lado del rango), "sesion" (extremo opuesto que lleva la sesión de trade) o "fvg" (FVG opuesto sin rellenar).
  5. La operación se sigue en velas de 1 minuto. Si una vela toca stop y objetivo a la vez, cuenta el stop (lo más prudente).
Los horarios son UTC fijos (no se ajustan al cambio de hora).
"""
from dataclasses import dataclass, field, replace
import csv, os, sys
import numpy as np
from zoneinfo import ZoneInfo
import datetime as _dt
_MAD = ZoneInfo("Europe/Madrid")


def hora_madrid(t):
    return _dt.datetime.fromtimestamp(int(t), _MAD)

DIR = os.path.dirname(os.path.abspath(__file__))


def cargar(nombre):
    ruta = os.path.join(DIR, "data", f"{nombre}_1m.csv")
    a = np.genfromtxt(ruta, delimiter=",", skip_header=1)
    a = a[np.argsort(a[:, 0])]
    return {"t": a[:, 0].astype(np.int64), "o": a[:, 1], "h": a[:, 2], "l": a[:, 3], "c": a[:, 4]}


def remuestrear(d, k):
    """Velas de k minutos ancladas a la hora UTC en punto."""
    if k == 1:
        return d
    g = d["t"] // (60 * k)
    cortes = np.flatnonzero(np.diff(g)) + 1
    ini = np.r_[0, cortes]
    fin = np.r_[cortes, len(g)]
    return {
        "t": (g[ini] * 60 * k).astype(np.int64),
        "o": d["o"][ini],
        "h": np.maximum.reduceat(d["h"], ini),
        "l": np.minimum.reduceat(d["l"], ini),
        "c": d["c"][fin - 1],
        "end": d["t"][fin - 1] + 60,  # fin de la vela
    }


@dataclass
class Cfg:
    tf: int = 5                      # temporalidad de entrada (1, 3 o 5 minutos)
    sesiones: tuple = ((0, 6, 6, 12), (7, 11, 11, 17))   # (rango_ini, rango_fin, trade_ini, trade_fin) horas UTC
    objetivo: str = "liq"            # "R2", "R3", "liq", "fvg"
    margen: float = 0.0              # margen del stop, en precio
    coste: float = 0.0               # coste por operación en precio (spread + comisión)
    min_rr: float = 1.0              # no entra si el objetivo queda a menos de esto en R
    max_riesgo: float = 1e18         # no entra si el stop queda a más de esto (en precio)
    atras_fvg: int = 12              # cuántas velas antes del barrido se admite que empiece el FVG
    espera_h: float = 4.0            # horas máximas dentro de la operación tras acabar la ventana
    una_por_ventana: bool = True
    horas_madrid: tuple = ((8, 11), (13, 16))         # ventanas de ENTRADA en hora de Madrid, p. ej. ((8, 11), (13, 16)); vacío = sin filtro
    niveles: tuple = ("Asia", "Londres", "PD", "PW")   # liquidez que puede barrer: mín/máx de Asia, de Londres, día anterior (PDH/PDL), semana anterior (PWH/PWL); "Sesion" = rango de referencia antiguo
    frescura_min: float = 90         # el iFVG debe llegar como mucho X minutos después de romper el nivel (0 = sin límite)
    cuerpo: bool = True              # la vela que invierte el iFVG debe ABRIR dentro/encima del hueco y CERRAR fuera (cuerpo que lo atraviesa)


def _fvgs(h, l, i0, i1):
    """FVG (puerta de 3 velas) cuyo tercer extremo está en [i0, i1]. Devuelve listas (idx_c3, tipo, borde_bajo, borde_alto)."""
    out = []
    for i in range(max(i0, 2), i1 + 1):
        if l[i] > h[i - 2]:
            out.append((i, 1, h[i - 2], l[i]))     # alcista: hueco [h[i-2], l[i]]
        elif h[i] < l[i - 2]:
            out.append((i, -1, h[i], l[i - 2]))    # bajista: hueco [h[i], l[i-2]]
    return out


def _salida(m1, i_ent, dir_, entrada, sl, tp, limite_t):
    """Sigue la operación en 1 minuto. Devuelve (precio_salida, motivo, t_salida)."""
    h, l, c, t = m1["h"], m1["l"], m1["c"], m1["t"]
    fin = np.searchsorted(t, limite_t)
    sub = slice(i_ent, max(fin, i_ent + 1))
    hh, ll = h[sub], l[sub]
    if dir_ == 1:
        tocar_sl, tocar_tp = ll <= sl, hh >= tp
    else:
        tocar_sl, tocar_tp = hh >= sl, ll <= tp
    isl = np.argmax(tocar_sl) if tocar_sl.any() else 10**9
    itp = np.argmax(tocar_tp) if tocar_tp.any() else 10**9
    if isl == 10**9 and itp == 10**9:
        j = len(hh) - 1
        return c[sub][j], "tiempo", t[sub][j]
    if isl <= itp:
        return sl, "SL", t[sub][isl]
    return tp, "TP", t[sub][itp]


NY = ZoneInfo("America/New_York")


def _grupos(m1, semanal):
    """Máximo y mínimo de cada día (o semana) de forex: el día empieza a las 17:00 de Nueva York; la semana, el domingo a las 17:00."""
    t = m1["t"]
    d0 = _dt.datetime.fromtimestamp(int(t[0]), _dt.timezone.utc).date() - _dt.timedelta(days=10)
    d1 = _dt.datetime.fromtimestamp(int(t[-1]), _dt.timezone.utc).date() + _dt.timedelta(days=3)
    lim = []
    d = d0
    while d <= d1:
        if not semanal or d.weekday() == 6:
            lim.append(_dt.datetime(d.year, d.month, d.day, 17, 0, tzinfo=NY).timestamp())
        d += _dt.timedelta(days=1)
    lim = np.array(lim)
    g = np.searchsorted(lim, t, side="right") - 1
    ini = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    hi = np.maximum.reduceat(m1["h"], ini)
    lo = np.minimum.reduceat(m1["l"], ini)
    return lim, {int(g[i]): (hi[j], lo[j]) for j, i in enumerate(ini)}


def _previo(lim, hl, tref, atras_max):
    g = int(np.searchsorted(lim, tref, side="right") - 1)
    for q in range(1, atras_max + 1):
        if g - q in hl:
            return hl[g - q]
    return None


def backtest(m1, cfg: Cfg):
    d = remuestrear(m1, cfg.tf)
    t, o, h, l, c = d["t"], d["o"], d["h"], d["l"], d["c"]
    fin_vela = d.get("end", t + 60)
    dias = np.unique(t // 86400)
    lim_d, hl_d = _grupos(m1, False)
    lim_s, hl_s = _grupos(m1, True)
    trades = []
    for dia in dias:
        base = dia * 86400
        for (ri, rf, ti, tf_, ) in cfg.sesiones:
            a, b = np.searchsorted(t, [base + ri * 3600, base + rf * 3600])
            if b - a < 3:
                continue
            rhi, rlo = h[a:b].max(), l[a:b].min()          # rango de referencia de la sesión (para objetivos "liq"/"sesion")
            ia, ib = np.searchsorted(t, [base + ti * 3600, base + tf_ * 3600])
            if ib - ia < 4:
                continue
            # niveles de liquidez que se pueden barrer: nombre -> (máximo, mínimo)
            niv = {}
            if "Sesion" in cfg.niveles:
                niv["Sesion"] = (rhi, rlo, base + rf * 3600)
            if "Asia" in cfg.niveles:
                x, y = np.searchsorted(t, [base, base + 6 * 3600])
                if y - x >= 3 and 6 <= ti:
                    niv["Asia"] = (h[x:y].max(), l[x:y].min(), base + 6 * 3600)
            if "Londres" in cfg.niveles:
                x, y = np.searchsorted(t, [base + 7 * 3600, base + 11 * 3600])
                if y - x >= 3 and ti >= 11:                 # solo cuando Londres ya ha terminado
                    niv["Londres"] = (h[x:y].max(), l[x:y].min(), base + 11 * 3600)
            tref = base + ti * 3600
            if "PD" in cfg.niveles:
                r = _previo(lim_d, hl_d, tref, 3)
                if r is not None: niv["PD"] = (r[0], r[1], base - 2 * 3600)
            if "PW" in cfg.niveles:
                r = _previo(lim_s, hl_s, tref, 1)
                if r is not None: niv["PW"] = (r[0], r[1], base - 2 * 3600)
            if not niv:
                continue
            tomada = False
            sw = {1: None, -1: None}     # 1 = barrió un máximo (busca venta); -1 = barrió un mínimo (busca compra)
            kini = int(np.searchsorted(t, min(v[2] for v in niv.values())))
            for k in range(max(kini, 1), ib):
                if tomada and cfg.una_por_ventana:
                    break
                for nom, (nh, nl, tk) in niv.items():
                    if t[k] < tk:
                        continue
                    if h[k] > nh:
                        if sw[1] is None:
                            if h[k - 1] <= nh:      # el barrido empieza cuando el precio ROMPE el nivel desde dentro
                                sw[1] = [k, h[k], {nom}, nh]
                        else:
                            sw[1][1] = max(sw[1][1], h[k]); sw[1][2].add(nom); sw[1][3] = min(sw[1][3], nh)
                    if l[k] < nl:
                        if sw[-1] is None:
                            if l[k - 1] >= nl:
                                sw[-1] = [k, l[k], {nom}, nl]
                        else:
                            sw[-1][1] = min(sw[-1][1], l[k]); sw[-1][2].add(nom); sw[-1][3] = max(sw[-1][3], nl)
                if k < ia:
                    continue
                for lado in (1, -1):
                    s = sw[lado]
                    if s is None or k <= s[0]:
                        continue
                    if cfg.frescura_min and (t[k] - t[s[0]]) > cfg.frescura_min * 60:
                        sw[lado] = None             # barrido demasiado viejo: ya no vale
                        continue
                    dir_ = -1 if lado == 1 else 1           # barrido arriba -> venta
                    # FVG a invertir: alcista tras barrer máximo (venta), bajista tras barrer mínimo (compra)
                    tipo = 1 if lado == 1 else -1
                    cand = [f for f in _fvgs(h, l, s[0] - cfg.atras_fvg, k - 1) if f[1] == tipo and f[0] >= ia - 2]
                    ok = None
                    for (i3, _, lo_g, hi_g) in cand:
                        if k <= i3:
                            continue
                        if dir_ == -1 and c[k] < lo_g and np.all(c[i3 + 1:k] >= lo_g) and (not cfg.cuerpo or o[k] >= lo_g):
                            ok = (i3, lo_g, hi_g)
                        if dir_ == 1 and c[k] > hi_g and np.all(c[i3 + 1:k] <= hi_g) and (not cfg.cuerpo or o[k] <= hi_g):
                            ok = (i3, lo_g, hi_g)
                    if ok is None:
                        continue
                    entrada = c[k]
                    sl = s[1] + cfg.margen if dir_ == -1 else s[1] - cfg.margen
                    riesgo = abs(sl - entrada)
                    if riesgo <= 0 or riesgo > cfg.max_riesgo:
                        continue
                    # objetivo
                    if cfg.objetivo.startswith("R"):
                        tp = entrada + dir_ * riesgo * float(cfg.objetivo[1:])
                    else:
                        tp = None
                        if cfg.objetivo == "sesion":
                            tp = l[ia:k + 1].min() if dir_ == -1 else h[ia:k + 1].max()   # extremo opuesto que lleva la sesión
                        if cfg.objetivo == "fvg":
                            lejos = [f for f in _fvgs(h, l, a, k) if f[1] == tipo]
                            lejos = [f for f in lejos if not np.any((l[f[0] + 1:k + 1] <= f[3]) & (h[f[0] + 1:k + 1] >= f[2]))]
                            if dir_ == -1:
                                aba = [f[3] for f in lejos if f[3] < entrada]   # venta: FVG alcista sin rellenar debajo, borde alto
                                tp = max(aba) if aba else None
                            else:
                                arr = [f[2] for f in lejos if f[2] > entrada]   # compra: FVG bajista sin rellenar arriba, borde bajo
                                tp = min(arr) if arr else None
                        if tp is None:
                            tp = rlo if dir_ == -1 else rhi
                    if (tp - entrada) * dir_ < riesgo * cfg.min_rr:
                        continue
                    t_ent = int(fin_vela[k])
                    if cfg.horas_madrid:
                        hm = hora_madrid(t_ent); hh = hm.hour + hm.minute / 60
                        if not any(a_ <= hh < b_ for a_, b_ in cfg.horas_madrid):
                            continue
                    i_ent = int(np.searchsorted(m1["t"], t_ent))
                    if i_ent >= len(m1["t"]):
                        continue
                    px, motivo, ts = _salida(m1, i_ent, dir_, entrada, sl, tp, base + tf_ * 3600 + cfg.espera_h * 3600)
                    r = ((px - entrada) * dir_ - cfg.coste) / riesgo
                    trades.append({"t": t_ent, "dir": dir_, "entrada": entrada, "sl": sl, "tp": tp, "salida": px,
                                   "motivo": motivo, "R": r, "riesgo": riesgo, "t_sal": int(ts),
                                   "niveles": "+".join(sorted(s[2])),
                                   "k": int(k), "i3": int(ok[0]), "s0": int(s[0]), "lo_g": ok[1], "hi_g": ok[2], "lvl": s[3],
                                   # características de la señal (para buscar filtros)
                                   "f_stop": riesgo, "f_hueco": ok[2] - ok[1], "f_profund": abs(s[1] - s[3]),
                                   "f_barras_barrido": k - s[0], "f_edad_hueco": k - ok[0],
                                   "f_cuerpo": abs(c[k] - o[k]), "f_rango": rhi - rlo,
                                   "f_hora": (t_ent % 86400) / 3600.0, "f_sesion": 0 if ti < 8 else 1,
                                   "f_dow": int((t_ent // 86400 + 3) % 7),
                                   "f_dist_obj_R": abs(tp - entrada) / riesgo})
                    tomada = True
                    break
    return trades


def estadisticas(trades):
    if not trades:
        return {"n": 0}
    R = np.array([x["R"] for x in trades])
    gan, per = R[R > 0].sum(), -R[R < 0].sum()
    eq = np.cumsum(R)
    dd = (np.maximum.accumulate(np.r_[0, eq]) - np.r_[0, eq]).max()
    return {"n": len(R), "wr": float((R > 0).mean()), "R_medio": float(R.mean()), "R_total": float(R.sum()),
            "pf": float(gan / per) if per > 0 else float("inf"), "dd_R": float(dd)}


def linea(nombre, st):
    if st["n"] == 0:
        return f"{nombre:<34} sin operaciones"
    return f"{nombre:<34} n={st['n']:<4} WR={st['wr']*100:5.1f}%  R/op={st['R_medio']:+.3f}  Rtot={st['R_total']:+7.1f}  PF={st['pf']:.2f}  DD={st['dd_R']:.1f}R"


if __name__ == "__main__":
    activo = sys.argv[1]
    coste_rel = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0    # coste como fracción del precio
    m1 = cargar(activo)
    precio = float(np.median(m1["c"]))
    print(f"{activo}: {len(m1['t'])} velas de 1 min, {np.datetime64(int(m1['t'][0]), 's')} -> {np.datetime64(int(m1['t'][-1]), 's')}")
    for tf in (1, 3, 5):
        for obj in ("R2", "R3", "liq", "fvg", "sesion"):
            cfg = Cfg(tf=tf, objetivo=obj, coste=precio * coste_rel)
            tr = backtest(m1, cfg)
            mitad = len(tr) // 2
            print(linea(f"M{tf} -> {obj}", estadisticas(tr)),
                  "| 1ª mitad %+.3f  2ª mitad %+.3f" % (estadisticas(tr[:mitad]).get("R_medio", 0), estadisticas(tr[mitad:]).get("R_medio", 0)))
