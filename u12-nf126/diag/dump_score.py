"""Run op_verify.py score unchanged, but save the per-chain series (e_loc, log|psi|, acceptance) collect_adaptive returns.
usage (from the verifier dir): python dump_score.py OUT.npz <op_verify score args...>"""
import sys, os, numpy as np
sys.path.insert(0, os.getcwd())
out = sys.argv.pop(1)
import op_verify
from qrec_verify import score as SC
_orig = SC.collect_adaptive
def wrapped(*a, **k):
    r = _orig(*a, **k)
    np.savez(out, e_loc=r["e_loc"], logabs=r["logabs"], acc=r["acc"], block=r["block"], n_burn=r["n_burn"], stop=r["stop"], wall_s=r["wall_s"])
    print(f"[dump] saved {out}: e_loc {r['e_loc'].shape}, stop {r['stop']}", flush=True)
    return r
SC.collect_adaptive = wrapped
sys.exit(op_verify.main(sys.argv[1:]))
