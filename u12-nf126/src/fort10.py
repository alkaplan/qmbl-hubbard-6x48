"""Reader for the unformatted fort.10 written by varbench Prep_stripes_wf.x (nh=288, nx=48)."""
import numpy as np

def read_fort10(path, nh=288, izeta=8):
    raw = open(path, "rb").read()
    n = np.frombuffer(raw[:4], "<i4")[0]
    b = raw[4:4 + n]
    off = 0
    def take(dt, cnt, shape=None):
        nonlocal off
        a = np.frombuffer(b, dt, cnt, off).copy()
        off += a.nbytes
        return a.reshape(shape, order="F") if shape else a
    d = {}
    d["v"] = take("<f8", nh*nh, (nh, nh)); d["vsz"] = take("<f8", nh*nh, (nh, nh)); d["vhd"] = take("<f8", nh*nh, (nh, nh))
    d["t"] = take("<f8", 4); d["U"] = take("<f8", 1)[0]
    d["ivic"] = take("<i2", nh*izeta, (nh, izeta)); d["ixc"] = take("<i2", nh*2, (nh, 2)); d["irif"] = take("<i2", nh)
    d["nelup"], d["neldo"] = take("<i4", 2)
    d["w"] = take("<f8", 4*nh*nh, (2*nh, 2*nh))
    for nm in ("n", "ns", "nr", "nb"):
        d["ivic"+nm] = take("<i2", nh*izeta*nh, (nh, izeta, nh)); d["indt"+nm] = take("<i4", nh)
    for nm in ("vjz", "vj", "vjh"):
        d[nm] = take("<f8", nh)
    d["back"] = take("<f8", nh*4, (nh, 4))
    for nm in ("dd", "dsw", "dek", "dup"):
        d[nm] = take("<f8", nh)
    ints = take("<i4", 11)
    d["iesm"], d["iesd"], d["iesh"] = ints[:3]; d["iback"] = ints[3:7]
    d["iesfree"], d["iessw"], d["ieskin"], d["iesup"] = ints[7:]
    d["muf"] = take("<f8", 1)[0]; d["stripe"] = take("<i4", 1)[0]; d["ioptr"] = take("<i4", 1)[0]
    d["alphav"] = take("<f8", 4); d["par"] = take("<f8", nh); d["eig"] = take("<f8", 2*nh)
    assert off == n, (off, n)
    return d
