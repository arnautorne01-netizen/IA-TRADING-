"""Variante 2 del stop hunt: el nivel es el mínimo/máximo reciente (últimas LOOK horas, con al menos 30 min de antigüedad),
no solo los de las killzones. Se barre dentro de la ventana HORAS y se entra con iFVG como en kz_sweep.py.
Uso: PAR=EURUSD LOOK=3 python3 -I kz_sweep2.py <salida.pkl>"""
import sys, os, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kz_sweep as K
import numpy as np, pandas as pd
from motor import remuestrear, _MAD
LOOK = float(os.environ.get("LOOK", 3)); PIP = 1e-4
M5 = remuestrear(K.m1, 5); t5 = M5["t"]; h5 = M5["h"]; l5 = M5["l"]
rows = []; ult = {1: -1, -1: -1}; prev = {1: -1, -1: -1}
nb = int(LOOK * 12)
for i in range(nb + 6, len(t5) - 2):
    hm = dt.datetime.fromtimestamp(int(t5[i]), _MAD); hh = hm.hour + hm.minute / 60
    if not (K.H0 <= hh < K.H1) or hm.weekday() > 4: continue
    if t5[i] - t5[i - nb] > (LOOK + 6) * 3600: continue          # huecos de fin de semana
    for s in (1, -1):
        lowv = l5 if s == 1 else -h5                              # en la vista el nivel es siempre un mínimo que se barre hacia abajo
        win = lowv[i - nb:i - 6]; nivel = win.min()
        if lowv[i - 6:i].min() <= nivel: continue                 # ya se había tocado en los últimos 30 min: no es un nivel limpio
        if lowv[i] >= nivel - 0.5 * PIP: continue
        t_niv = int(t5[i - nb + int(np.argmin(win))])             # cuándo se formó ese mínimo
        seg = int(prev[s] > 0 and t_niv >= prev[s] and t5[i] - prev[s] < 4 * 3600)   # el nivel lo creó el stop hunt anterior: segundo barrido
        if not seg and t5[i] - ult[s] < 3600: continue
        n0 = len(rows); K.probar(s, nivel, int(t5[i]), int(t5[i]) + 4 * 3600, "reciente", rows)
        if len(rows) > n0: rows[-1]["seg"] = seg
        ult[s] = int(t5[i]); prev[s] = int(t5[i])
df = pd.DataFrame(rows).sort_values("t") if rows else pd.DataFrame()
df.to_pickle(sys.argv[1]); print(len(df), "operaciones")
