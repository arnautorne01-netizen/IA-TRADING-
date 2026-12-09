"""Convierte los CSV de HistData.com (ASCII, 1 minuto, hora EST = UTC-5 fija) en backtest/data/<ACTIVO>_1m.csv (UTC).
Uso: python3 importar_histdata.py EURUSD carpeta_con_csvs"""
import sys, glob, os, datetime as dt, csv
activo, carpeta = sys.argv[1], sys.argv[2]
filas = {}
for f in sorted(glob.glob(os.path.join(carpeta, "**", "*.csv"), recursive=True)):
    for ln in open(f):
        p = ln.strip().split(";")
        if len(p) < 5: continue
        t = int(dt.datetime.strptime(p[0], "%Y%m%d %H%M%S").replace(tzinfo=dt.timezone.utc).timestamp()) + 5 * 3600
        filas[t] = (p[1], p[2], p[3], p[4], 0)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", f"{activo}_1m.csv")
with open(out, "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["t", "o", "h", "l", "c", "v"])
    for t in sorted(filas): w.writerow((t,) + filas[t])
ts = sorted(filas)
print(activo, len(ts), "velas", dt.datetime.fromtimestamp(ts[0], dt.timezone.utc), "->", dt.datetime.fromtimestamp(ts[-1], dt.timezone.utc))
