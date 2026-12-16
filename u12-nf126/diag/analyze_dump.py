"""Diagnostics of a dump_score.py npz: verifier gates plus per-chain / time-segment / block-size scans."""
import sys, os, numpy as np
sys.path.insert(0, os.environ.get("QMBL_VERIFIER", os.path.expanduser("~/bundle_u12/verifier")))
from qrec_verify import stats as S
d = np.load(sys.argv[1]); e, la, acc = d["e_loc"], d["logabs"], d["acc"]
skip = int(sys.argv[2]) if len(sys.argv) > 2 else 0          # steps per chain to drop (burn-in test)
e, la = e[:, skip:], la[:, skip:]
acc = acc[:, -(-skip // int(d["block"])):]                   # drop every block that holds a skipped step
if acc.shape[1] < 4: acc = None                            # diagnose needs 4 acceptance blocks
m, n = e.shape
print(f"{sys.argv[1]}: {m} chains x {n} steps (skip {skip}), stop {d['stop']}, wall {float(d['wall_s'])/60:.1f} min")
D = S.diagnose(e, la, acc, per_site_divisor=288)
print(f"E {D.mean:.4f} sigma {D.sigma:.4f} var {D.variance:.2f}")
for g in D.gates: print(f"  gate {g.name:16s} {g.status:4s} {g.detail}")
cm = e.mean(1); it, _ = S.iat_sokal(e.mean(0))
print(f"per-chain means: sd {cm.std(ddof=1):.3f}, expected iid sd {e.std()/np.sqrt(n):.3f}; min {cm.min():.2f} max {cm.max():.2f}")
print(f"IAT of chain-avg series {it:.2f} steps; naive sigma {e.std()/np.sqrt(e.size):.4f}")
for bs in (1, 2, 4, 8, 16, 32, 64):
    k = n // bs
    if k < 4: break
    bm = e[:, :k * bs].mean(0).reshape(k, bs).mean(1); print(f"  block {bs:3d} steps: sigma {bm.std(ddof=1)/np.sqrt(k):.4f} ({k} blocks)")
t = n // 3
for nm, sl in (("first third", slice(0, t)), ("middle", slice(t, 2 * t)), ("last third", slice(2 * t, None))):
    x = e[:, sl]; print(f"  {nm:12s} E {x.mean():.4f} +- {x.mean(1).std(ddof=1)/np.sqrt(m):.4f} (chain-mean err)")
seg = 8; L = n // seg
print("  time segments:", " ".join(f"{e[:, i*L:(i+1)*L].mean():.3f}" for i in range(seg)))
early = e[:, :max(1, n // 8)].mean(1); late = e[:, n // 2:].mean(1)
o = np.argsort(early)[:8]
print("  8 lowest early chains: early", np.round(early[o], 2), "late", np.round(late[o], 2))
print("  logabs chain medians: spread", round(float(np.ptp(np.median(la, 1))), 2), "corr(early E, early logabs)",
      round(float(np.corrcoef(early, la[:, :max(1, n // 8)].mean(1))[0, 1]), 3))
