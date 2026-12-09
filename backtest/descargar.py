"""Descarga velas de 1 minuto para el motor de backtesting.
Uso: python3 descargar.py bitstamp BTCUSD 2025-01-01   |   python3 descargar.py twelve EUR/USD 2026-09-01
Guarda CSV (t,o,h,l,c,v) en backtest/data/<ACTIVO>_1m.csv, t en segundos UNIX (UTC)."""
import csv, json, subprocess, sys, time, datetime as dt, os

def get(url):
    for _ in range(4):
        r = subprocess.run(["curl", "-sS", "-m", "60", url], capture_output=True, text=True)
        try:
            return json.loads(r.stdout)
        except Exception:
            time.sleep(3)
    raise RuntimeError("sin respuesta: " + url)

def ts(d): return int(dt.datetime.strptime(d, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp())

def bitstamp(par, desde, hasta):
    par_l = par.lower(); rows = {}; t = desde
    while t < hasta:
        d = get(f"https://www.bitstamp.net/api/v2/ohlc/{par_l}/?step=60&limit=1000&start={t}")
        o = d["data"]["ohlc"]
        if not o: break
        for x in o: rows[int(x["timestamp"])] = (x["open"], x["high"], x["low"], x["close"], x["volume"])
        nt = int(o[-1]["timestamp"]) + 60
        if nt <= t: break
        t = nt; time.sleep(0.15)
    return rows

def twelve(sim, desde, hasta):
    rows = {}; fin = hasta
    while fin > desde:
        e = dt.datetime.fromtimestamp(fin, dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        d = get(f"https://api.twelvedata.com/time_series?symbol={sim}&interval=1min&outputsize=5000&timezone=UTC&end_date={e.replace(" ", "%20")}")
        if d.get("status") != "ok":
            if "run out of API credits" in str(d) or d.get("code") == 429: time.sleep(62); continue
            print("fin:", d.get("message")); break
        v = d["values"]
        for x in v:
            t = int(dt.datetime.strptime(x["datetime"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp())
            rows[t] = (x["open"], x["high"], x["low"], x["close"], 0)
        antes = min(rows); nuevo = int(dt.datetime.strptime(v[-1]["datetime"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=dt.timezone.utc).timestamp())
        if nuevo >= fin: break
        fin = nuevo - 60; time.sleep(8)
    return {t: r for t, r in rows.items() if t >= desde}

if __name__ == "__main__":
    fuente, activo, d0 = sys.argv[1:4]
    desde, hasta = ts(d0), int(time.time())
    rows = bitstamp(activo, desde, hasta) if fuente == "bitstamp" else twelve(activo, desde, hasta)
    nombre = activo.replace("/", "")
    ruta = os.path.join(os.path.dirname(__file__), "data", f"{nombre}_1m.csv")
    with open(ruta, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t", "o", "h", "l", "c", "v"])
        for t in sorted(rows): w.writerow((t,) + rows[t])
    print(nombre, len(rows), "velas", dt.datetime.fromtimestamp(min(rows), dt.timezone.utc), "->", dt.datetime.fromtimestamp(max(rows), dt.timezone.utc))
