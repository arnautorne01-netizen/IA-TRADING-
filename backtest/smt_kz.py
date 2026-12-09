"""Estrategia 2 + filtro SMT con DXY, objetivo fijo 0,4R. Uso: python3 -I smt_kz.py <kz_sweep2.pkl> <salida.pkl>
SMT (alcista en compras): EURUSD hace nuevo mínimo en la ventana de 2h del barrido y el DXY NO hace nuevo máximo."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
A = np.load(os.environ.get("DXYFILE", "/tmp/claude-0/s/623078104602/scratchpad/dxy_c.npy")); TT, DX, EU = A[0].astype(np.int64), A[1], A[2]
d = pd.read_pickle(sys.argv[1])
def smt(ts, s, W=120):
    i = int(np.searchsorted(TT, ts))
    if i < 2 * W: return False
    if s == 1: return bool(EU[i-W:i+1].min() < EU[i-2*W:i-W].min() and not (DX[i-W:i+1].max() > DX[i-2*W:i-W].max()))
    return bool(EU[i-W:i+1].max() > EU[i-2*W:i-W].max() and not (DX[i-W:i+1].min() < DX[i-2*W:i-W].min()))
d["smt"] = [smt(x.x_ts, int(x.dir)) for x in d.itertuples()]
d[d.smt].to_pickle(sys.argv[2]); print(len(d), "con SMT:", int(d.smt.sum()))
