"""run_sr.py checkpoint (theta) -> one npz for host_gen.py: python export_state.py sr.pkl state.npz [U]
(no argument other than the record npz: the record state itself)."""
import os, sys, pickle, numpy as np
import jax
jax.config.update("jax_enable_x64", True)
from sjb import load_npz, init_params, extend_params
from opt import expand
from host_gen import PKEYS

here = os.path.dirname(os.path.abspath(__file__))
P = load_npz(os.path.join(here, "record_6x48_U8_N132.npz"))
src, out = sys.argv[1], sys.argv[2]
U = float(sys.argv[3]) if len(sys.argv) > 3 else 8.0
if src == "record":
    p = extend_params(P, init_params(P))
else:
    p = expand(pickle.load(open(src, "rb"))["theta"])
np.savez(out, U=U, **{k: np.asarray(P[k]) for k in PKEYS}, **{k: np.asarray(v, np.float64) for k, v in p.items()})
print(out, {k: np.shape(v) for k, v in p.items()})
