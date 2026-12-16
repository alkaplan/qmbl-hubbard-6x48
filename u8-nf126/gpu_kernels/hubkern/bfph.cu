// Backflow Slater-Jastrow state in the particle-hole basis (VarBench 6x48 stripe state,
// programs/vmc_hubbard/Main_stripes_wf.f in github.com/varbench/methods), one LxL determinant.
//
// Particles: up electrons (species 0) and down holes (species 1); L of them in total.
// Site codes c: 1 = doublon (up, no hole), -1 = empty (hole only), 2 = singly up (up + hole),
// 0 = singly down (neither).  Row of a particle of species s at site m (backflow/backflowb):
//   c(m) == 2 : z[m+sL] + sum_t [c(j_t)==0] b2[m,t] hs z[j_t+sL] + [c(j_t)==(s?1:-1)] b3[m,t] hs z[j_t+sL]
//   otherwise : sum_t [c(j_t)==2s-1] b1[m,t] hs z[j_t+sL] + (any such ? b4[m] : 1) z[m+sL]
//               + sum_t [c(j_t)==0] b3[m,t] hs z[j_t+sL]
// with j_t = sh_nbr[m, t] (t < NSH), hs = hopsign[s]; b1..b3 are per (row site m, slot t), b4 per site.
// A row is stored as NSH+1 coefficients on the z rows (m, j_0..j_{NSH-1}) of its species.
//
// Central table per walker: W = z * Ainv  (2L x L), Ainv[orbital, label].  For a move changing
// the rows of particles K, det ratio = det(M), M[h, c] = sum_t coef_h[t] W[zrow_h[t], K_c].
#ifndef REAL
#define REAL double
#endif
#ifndef NSH
#define NSH 4
#endif
#ifndef KMAX
#define KMAX 24
#endif
#define FULL 0xffffffffu
typedef REAL real;

struct Geo {
    int L, NH;                           // sites, hop neighbours per site
    const int *__restrict__ shn;         // (L, NSH) backflow shell neighbours
    const int *__restrict__ shs;         // (NSH,) shell index of each slot
    const int *__restrict__ hn;          // (L, NH) hopping neighbours
    const real *__restrict__ b;          // bsite (L,NSH,3), b4 (L), hopsign (2)
    const real *__restrict__ lv;         // (L, L) density Jastrow on m = n_up - n_hole
    const real *__restrict__ lvz;        // (L, L) Jastrow on s = n_up + n_hole
    real tamp0, tamp1;                   // kinetic amplitude of an up hop / a hole hop
    real U;
};

__device__ __forceinline__ int has_part(int c, int s) { return s ? (c == -1 || c == 2) : (c == 1 || c == 2); }
__device__ __forceinline__ int mval(int c) { return c == 1 ? 1 : (c == -1 ? -1 : 0); }
__device__ __forceinline__ int sval(int c) { return c == 2 ? 2 : (c == 0 ? 0 : 1); }
// code after removing / adding a particle of species s
__device__ __forceinline__ int c_remove(int c, int s) { return s ? (c == -1 ? 0 : 1) : (c == 1 ? 0 : -1); }
__device__ __forceinline__ int c_add(int c, int s) { return s ? (c == 0 ? -1 : 2) : (c == 0 ? 1 : 2); }

// codes with an optional two-site modification (a -> ca, b -> cb)
struct Codes {
    const signed char *c; int a, b, ca, cb;
    __device__ __forceinline__ int operator()(int j) const { return j == a ? ca : (j == b ? cb : (int)c[j]); }
};

__device__ void row_coefs(const Geo &g, const Codes &C, int m, int s, real *coef) {
    // b layout: bsite[(m * NSH + t) * 3 + type] (type 0..2 = b1..b3), b4[m] at L*NSH*3, hopsign[2] after.
    const real *bm = g.b + m * NSH * 3;
    const real hs = g.b[g.L * (NSH * 3 + 1) + s];
    int cm = C(m);
    if (cm == 2) {
        coef[0] = 1;
        int tgt = s ? 1 : -1;
        for (int t = 0; t < NSH; t++) {
            int cj = C(g.shn[m * NSH + t]);
            coef[1 + t] = cj == 0 ? bm[t * 3 + 1] * hs : (cj == tgt ? bm[t * 3 + 2] * hs : (real)0);
        }
    } else {
        int near = 2 * s - 1;
        bool occ = false;
        for (int t = 0; t < NSH; t++) {
            int cj = C(g.shn[m * NSH + t]);
            if (cj == near) { occ = true; coef[1 + t] = bm[t * 3 + 0] * hs; }
            else coef[1 + t] = cj == 0 ? bm[t * 3 + 2] * hs : (real)0;
        }
        coef[0] = occ ? g.b[g.L * NSH * 3 + m] : (real)1;
    }
}

__device__ __forceinline__ int zrow(const Geo &g, int m, int s, int t) {
    return (t == 0 ? m : g.shn[m * NSH + t - 1]) + s * g.L;
}

// Build the full LxL matrix A[label, :] for each walker (one block per walker).
extern "C" __global__ void bf_build(const real *__restrict__ z, const int *__restrict__ shn,
                                    const int *__restrict__ shs, const real *__restrict__ b,
                                    int L, const signed char *__restrict__ codes,
                                    const short *__restrict__ lab, real *A) {
    int w = blockIdx.x;
    Geo g; g.L = L; g.shn = shn; g.shs = shs; g.b = b;
    Codes C{codes + (size_t)w * L, -1, -1, 0, 0};
    real *Aw = A + (size_t)w * L * L;
    const short *lw = lab + (size_t)w * 2 * L;
    for (int ps = threadIdx.y; ps < 2 * L; ps += blockDim.y) {
        int s = ps / L, m = ps % L;
        int label = lw[s * L + m];
        if (label < 0) continue;
        real coef[NSH + 1];
        row_coefs(g, C, m, s, coef);
        for (int o = threadIdx.x; o < L; o += blockDim.x) {
            real acc = 0;
            for (int t = 0; t <= NSH; t++) acc += coef[t] * z[(size_t)zrow(g, m, s, t) * L + o];
            Aw[(size_t)label * L + o] = acc;
        }
    }
}

// ------------------------------------------------------------------ warp-level helpers
struct HopScratch {          // per warp, in shared memory
    real M[KMAX * KMAX];
    real coef[KMAX * (NSH + 1)];
    int site[KMAX], spec[KMAX], label[KMAX];
};

// Determine the changed rows K of hop (species s, a -> b) and return k (warp-uniform).
__device__ int hop_rows(const Geo &g, const signed char *c, const short *lab, int s, int a, int bsite,
                        HopScratch &h, int lane) {
    const int L = g.L;
    int ca = c[a], cb = c[bsite];
    Codes Cold{c, -1, -1, 0, 0};
    Codes Cnew{c, a, bsite, c_remove(ca, s), c_add(cb, s)};
    int moved = lab[s * L + a];
    bool changed = false;
    int m = -1, sp = lane & 1, label = -1;
    real cn[NSH + 1];
    if (lane < 2 * (2 + 2 * NSH)) {
        int slot = lane >> 1;
        m = slot == 0 ? a : (slot == 1 ? bsite : g.shn[(slot < 2 + NSH ? a : bsite) * NSH + (slot - 2) % NSH]);
        bool dup = false;
        for (int q = 0; q < slot; q++) {
            int mq = q == 0 ? a : (q == 1 ? bsite : g.shn[(q < 2 + NSH ? a : bsite) * NSH + (q - 2) % NSH]);
            dup |= mq == m;
        }
        if (!dup && has_part(Cnew(m), sp)) {
            label = (m == bsite && sp == s) ? moved : lab[sp * L + m];
            int mold = (m == bsite && sp == s) ? a : m;
            real co[NSH + 1];
            row_coefs(g, Cnew, m, sp, cn);
            row_coefs(g, Cold, mold, sp, co);
            changed = mold != m;
            for (int t = 0; t <= NSH; t++) changed |= cn[t] != co[t];
        }
    }
    unsigned msk = __ballot_sync(FULL, changed);
    int k = __popc(msk);
    if (changed) {
        int r = __popc(msk & ((1u << lane) - 1));
        h.site[r] = m; h.spec[r] = sp; h.label[r] = label;
        for (int t = 0; t <= NSH; t++) h.coef[r * (NSH + 1) + t] = cn[t];
    }
    __syncwarp();
    return k;
}

// M[h, c] = sum_t coef_h[t] W[zrow_h[t], label_c]
__device__ void build_M(const Geo &g, const real *__restrict__ W, HopScratch &h, int k, int lane) {
    const int L = g.L;
    for (int idx = lane; idx < k * k; idx += 32) {
        int r = idx / k, cc = idx % k;
        int col = h.label[cc];
        real acc = 0;
        for (int t = 0; t <= NSH; t++) {
            real co = h.coef[r * (NSH + 1) + t];
            if (co != (real)0) acc += co * W[(size_t)zrow(g, h.site[r], h.spec[r], t) * L + col];
        }
        h.M[r * KMAX + cc] = acc;
    }
    __syncwarp();
}

// det of the k x k matrix in h.M (destroyed), partial pivoting; lanes over rows (lane, lane + 32), k <= 64.
__device__ real warp_det(real *M, int k, int lane) {
    real det = 1;
    for (int p = 0; p < k; p++) {
        real v = (real)-1;
        int piv = lane;
        for (int r = lane; r < k; r += 32)
            if (r >= p && fabs(M[r * KMAX + p]) > v) { v = fabs(M[r * KMAX + p]); piv = r; }
        for (int o = 16; o > 0; o >>= 1) {
            real v2 = __shfl_xor_sync(FULL, v, o);
            int p2 = __shfl_xor_sync(FULL, piv, o);
            if (v2 > v || (v2 == v && p2 < piv)) { v = v2; piv = p2; }
        }
        if (piv != p) {
            for (int cc = lane; cc < k; cc += 32) {
                real t = M[p * KMAX + cc]; M[p * KMAX + cc] = M[piv * KMAX + cc]; M[piv * KMAX + cc] = t;
            }
            det = -det;
        }
        __syncwarp();
        real d = M[p * KMAX + p];
        det *= d;
        if (d == (real)0) { __syncwarp(); return 0; }
        for (int r = lane; r < k; r += 32)
            if (r > p) {
                real f = M[r * KMAX + p] / d;
                for (int cc = p + 1; cc < k; cc++) M[r * KMAX + cc] -= f * M[p * KMAX + cc];
            }
        __syncwarp();
    }
    return det;
}

__device__ real jastrow_dlog(const Geo &g, const real *Fm, const real *Fs, int a, int bsite, int ca, int cb,
                             int ca2, int cb2) {
    const int L = g.L;
    real dma = mval(ca2) - mval(ca), dmb = mval(cb2) - mval(cb);
    real dsa = sval(ca2) - sval(ca), dsb = sval(cb2) - sval(cb);
    real r = dma * Fm[a] + dmb * Fm[bsite] + dsa * Fs[a] + dsb * Fs[bsite];
    r += (real)0.5 * (dma * dma * g.lv[a * L + a] + dmb * dmb * g.lv[bsite * L + bsite]) + dma * dmb * g.lv[a * L + bsite];
    r += (real)0.5 * (dsa * dsa * g.lvz[a * L + a] + dsb * dsb * g.lvz[bsite * L + bsite]) + dsa * dsb * g.lvz[a * L + bsite];
    return r;
}

// ------------------------------------------------------------------ local energy
// One block per walker, WPB warps; each warp takes hops (s, a, d) in turn.
// eloc[w] = sum_hops tamp_s * psi(x')/psi(x) + U * #doublons.  ratios (optional): (B, 2*L*NH).
extern "C" __global__ void bf_eloc(const real *__restrict__ z, const int *__restrict__ shn,
                                   const int *__restrict__ shs, const int *__restrict__ hn, int NH,
                                   const real *__restrict__ b, const real *__restrict__ lv,
                                   const real *__restrict__ lvz, real tamp0, real tamp1, real U,
                                   int L, const signed char *__restrict__ codes,
                                   const short *__restrict__ lab, const real *__restrict__ W,
                                   const real *__restrict__ F, real *eloc, real *ratios) {
    extern __shared__ __align__(16) char smem[];
    const int w = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    Geo g; g.L = L; g.NH = NH; g.shn = shn; g.shs = shs; g.hn = hn; g.b = b; g.lv = lv; g.lvz = lvz;
    HopScratch *hs = (HopScratch *)smem;
    real *Fm = (real *)(hs + nw);
    real *Fs = Fm + L;
    real *red = Fs + L;
    signed char *c = (signed char *)(red + nw);
    short *lb = (short *)(c + ((L + 15) & ~15));
    for (int i = threadIdx.x; i < L; i += blockDim.x) {
        c[i] = codes[(size_t)w * L + i];
        Fm[i] = F[(size_t)w * 2 * L + i];
        Fs[i] = F[(size_t)w * 2 * L + L + i];
        lb[i] = lab[(size_t)w * 2 * L + i];
        lb[L + i] = lab[(size_t)w * 2 * L + L + i];
    }
    __syncthreads();
    const real *Ww = W + (size_t)w * 2 * L * L;
    real ek = 0;
    for (int hop = warp; hop < 2 * L * NH; hop += nw) {
        int s = hop / (L * NH), a = (hop / NH) % L, d = hop % NH;
        int bs = hn[a * NH + d];
        real ratio = 0;
        if (bs >= 0 && has_part(c[a], s) && !has_part(c[bs], s)) {
            int k = hop_rows(g, c, lb, s, a, bs, hs[warp], lane);
            build_M(g, Ww, hs[warp], k, lane);
            real det = warp_det(hs[warp].M, k, lane);
            int ca = c[a], cb = c[bs];
            real dj = jastrow_dlog(g, Fm, Fs, a, bs, ca, cb, c_remove(ca, s), c_add(cb, s));
            ratio = det * exp(dj);
            ek += (s ? tamp1 : tamp0) * ratio;
        }
        if (ratios && lane == 0) ratios[(size_t)w * 2 * L * NH + hop] = ratio;
    }
    if (lane == 0) red[warp] = ek;
    __syncthreads();
    if (threadIdx.x == 0) {
        real e = 0;
        for (int q = 0; q < nw; q++) e += red[q];
        int D = 0;
        for (int i = 0; i < L; i++) D += c[i] == 1;
        eloc[w] = e + U * (real)D;
    }
}

// ------------------------------------------------------------------ Metropolis sweep
// Inverse of the k x k matrix M (lanes over rows), Gauss-Jordan with partial pivoting.
// aug: KMAX x 2KMAX scratch.  Result written to Minv (k x k, row stride KMAX).
__device__ void warp_inv(const real *M, real *aug, real *Minv, int k, int lane) {
    const int S = 2 * KMAX;
    for (int idx = lane; idx < k * 2 * k; idx += 32) {
        int r = idx / (2 * k), cc = idx % (2 * k);
        aug[r * S + cc] = cc < k ? M[r * KMAX + cc] : (real)(cc - k == r);
    }
    __syncwarp();
    for (int p = 0; p < k; p++) {
        real v = lane >= p && lane < k ? fabs(aug[lane * S + p]) : (real)-1;
        int piv = lane;
        for (int o = 16; o > 0; o >>= 1) {
            real v2 = __shfl_xor_sync(FULL, v, o);
            int p2 = __shfl_xor_sync(FULL, piv, o);
            if (v2 > v || (v2 == v && p2 < piv)) { v = v2; piv = p2; }
        }
        if (piv != p)
            for (int cc = lane; cc < 2 * k; cc += 32) {
                real t = aug[p * S + cc]; aug[p * S + cc] = aug[piv * S + cc]; aug[piv * S + cc] = t;
            }
        __syncwarp();
        real d = (real)1 / aug[p * S + p];
        __syncwarp();
        for (int cc = lane; cc < 2 * k; cc += 32) aug[p * S + cc] *= d;
        __syncwarp();
        if (lane < k && lane != p) {
            real f = aug[lane * S + p];
            for (int cc = 0; cc < 2 * k; cc++) aug[lane * S + cc] -= f * aug[p * S + cc];
        }
        __syncwarp();
    }
    for (int idx = lane; idx < k * k; idx += 32) Minv[(idx / k) * KMAX + idx % k] = aug[(idx / k) * S + k + idx % k];
    __syncwarp();
}

__device__ __forceinline__ unsigned long long xs_next(unsigned long long &st) {
    st ^= st << 13; st ^= st >> 7; st ^= st << 17; return st;
}
__device__ __forceinline__ double xs_unif(unsigned long long &st) { return (xs_next(st) >> 11) * (1.0 / 9007199254740992.0); }

#define CMAX 8
struct ChildScratch {
    int nchg, chg[CMAX], cnew[CMAX];
    int nmv[2], from[2][CMAX], to[2][CMAX];
};
__device__ int child_rows_ov(const Geo &g, const signed char *cp, const short *lab,
                             ChildScratch &cs, HopScratch &h, int lane, int *par);
__device__ real jastrow_dlog_n(const Geo &g, const real *Fm, const real *Fs, const signed char *cp,
                               const ChildScratch &cs);

// One block per walker.  Each step proposes a random (species, site, direction) hop; infeasible
// proposals are rejected (symmetric proposal); with probability pex the step instead swaps the full occupations of
// two random sites (the verifier's exchange move).  Accepted moves update W by the rank-k Woodbury
//   W' = W - W[:, K] Minv (Y - E_K^T),  Y = U_new Ainv (rows built from W),
// plus codes, labels, Jastrow fields and log|det| / sign.
// scratch per walker: 2 * KMAX * L + 2L * KMAX reals.
extern "C" __global__ void bf_sweep(const int *__restrict__ shn, const int *__restrict__ shs,
                                    const int *__restrict__ hn, int NH, const real *__restrict__ b,
                                    const real *__restrict__ lv, const real *__restrict__ lvz, int L,
                                    signed char *codes, short *lab, real *W, real *F, double *logdet,
                                    double *sign, unsigned long long *rng, int nsteps, int *nacc,
                                    real *scratch, double pex) {
    extern __shared__ __align__(16) char smem[];
    const int w = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nt = blockDim.x;
    Geo g; g.L = L; g.NH = NH; g.shn = shn; g.shs = shs; g.hn = hn; g.b = b; g.lv = lv; g.lvz = lvz;
    HopScratch &h = *(HopScratch *)smem;
    real *Minv = (real *)(&h + 1);
    real *aug = Minv + KMAX * KMAX;
    real *Fm = aug + KMAX * 2 * KMAX;
    real *Fs = Fm + L;
    signed char *c = (signed char *)(Fs + L);
    short *lb = (short *)(c + ((L + 15) & ~15));
    ChildScratch &cs = *(ChildScratch *)(lb + 2 * L);
    __shared__ int sh_go, sh_k;
    __shared__ double sh_ld; __shared__ int sh_sg;

    signed char *cw = codes + (size_t)w * L;
    short *lw = lab + (size_t)w * 2 * L;
    real *Ww = W + (size_t)w * 2 * L * L;
    real *Fw = F + (size_t)w * 2 * L;
    real *Y = scratch + (size_t)w * (2 * KMAX * L + 2 * L * KMAX);
    real *X = Y + KMAX * L;
    real *Wk = X + KMAX * L;
    for (int i = tid; i < L; i += nt) { c[i] = cw[i]; Fm[i] = Fw[i]; Fs[i] = Fw[L + i]; lb[i] = lw[i]; lb[L + i] = lw[L + i]; }
    unsigned long long st = rng[w];
    double ld = logdet[w]; double sg = sign[w];
    int acc = 0;
    __syncthreads();
    for (int step = 0; step < nsteps; step++) {
        if (warp == 0) {
            int s = 0, a = 0, bs = -1, go = 0, ex = 0;
            if (lane == 0) {
                ex = pex > 0.0 && xs_unif(st) < pex;
                unsigned long long r = xs_next(st);
                if (ex) {
                    a = (int)(r % (unsigned long long)L); bs = (int)((r >> 32) % (unsigned long long)L);
                    go = a != bs && c[a] != c[bs];
                    if (go) { cs.nchg = 2; cs.chg[0] = a; cs.cnew[0] = c[bs]; cs.chg[1] = bs; cs.cnew[1] = c[a]; }
                } else {
                    s = (int)(r & 1); a = (int)((r >> 1) % (unsigned long long)L); int d = (int)((r >> 33) % (unsigned long long)NH);
                    bs = hn[a * NH + d];
                    go = bs >= 0 && has_part(c[a], s) && !has_part(c[bs], s);
                    if (go) {
                        cs.nchg = 2; cs.chg[0] = a; cs.cnew[0] = c_remove(c[a], s); cs.chg[1] = bs; cs.cnew[1] = c_add(c[bs], s);
                        cs.nmv[s] = 1; cs.nmv[1 - s] = 0; cs.from[s][0] = a; cs.to[s][0] = bs;
                    }
                }
            }
            go = __shfl_sync(FULL, go, 0); ex = __shfl_sync(FULL, ex, 0);
            s = __shfl_sync(FULL, s, 0); a = __shfl_sync(FULL, a, 0); bs = __shfl_sync(FULL, bs, 0);
            __syncwarp();
            int k = -1;
            if (go) {
                if (ex) { int par; k = child_rows_ov(g, c, lb, cs, h, lane, &par); }
                else k = hop_rows(g, c, lb, s, a, bs, h, lane);
                go = k >= 0;
            }
            if (go) {
                build_M(g, Ww, h, k, lane);
                for (int idx = lane; idx < k * k; idx += 32) Minv[(idx / k) * KMAX + idx % k] = h.M[(idx / k) * KMAX + idx % k];
                __syncwarp();
                real det = warp_det(Minv, k, lane);
                real dj = jastrow_dlog_n(g, Fm, Fs, c, cs);
                double p = (double)det * (double)det * exp(2.0 * (double)dj);
                double u = lane == 0 ? xs_unif(st) : 0.0;
                u = __shfl_sync(FULL, u, 0);
                go = u < p && det != (real)0;
                if (go) {
                    warp_inv(h.M, aug, Minv, k, lane);
                    if (lane == 0) { sh_ld = log(fabs((double)det)); sh_sg = det < 0 ? -1 : 1; }
                }
                if (lane == 0) sh_k = k;
            }
            if (lane == 0) sh_go = go;
        }
        __syncthreads();
        const int go_all = sh_go;
        __syncthreads();                 // warp 0 rewrites sh_go in the next step
        if (!go_all) continue;
        const int k = sh_k;
        // Y = U_new Ainv - E_K^T  (k x L)
        for (int idx = tid; idx < k * L; idx += nt) {
            int r = idx / L, col = idx % L;
            real acc2 = 0;
            for (int t = 0; t <= NSH; t++) {
                real co = h.coef[r * (NSH + 1) + t];
                if (co != (real)0) acc2 += co * Ww[(size_t)zrow(g, h.site[r], h.spec[r], t) * L + col];
            }
            if (col == h.label[r]) acc2 -= 1;
            Y[idx] = acc2;
        }
        for (int idx = tid; idx < 2 * L * k; idx += nt) {
            int r = idx / k, q = idx % k;
            Wk[idx] = Ww[(size_t)r * L + h.label[q]];
        }
        __syncthreads();
        for (int idx = tid; idx < k * L; idx += nt) {
            int r = idx / L, col = idx % L;
            real acc2 = 0;
            for (int q = 0; q < k; q++) acc2 += Minv[r * KMAX + q] * Y[q * L + col];
            X[idx] = acc2;
        }
        __syncthreads();
        for (int idx = tid; idx < 2 * L * L; idx += nt) {
            int r = idx / L, col = idx % L;
            real acc2 = 0;
            for (int q = 0; q < k; q++) acc2 += Wk[r * k + q] * X[q * L + col];
            Ww[idx] -= acc2;
        }
        // configuration, labels, Jastrow fields
        for (int i = tid; i < L; i += nt) {
            real fm = 0, fs = 0;
            for (int q = 0; q < cs.nchg; q++) {
                int j = cs.chg[q];
                fm += lv[i * L + j] * (mval(cs.cnew[q]) - mval(c[j]));
                fs += lvz[i * L + j] * (sval(cs.cnew[q]) - sval(c[j]));
            }
            Fm[i] += fm; Fs[i] += fs;
        }
        __syncthreads();
        if (tid == 0) {
            for (int sp = 0; sp < 2; sp++) {
                short mvl[CMAX];
                for (int r = 0; r < cs.nmv[sp]; r++) mvl[r] = lb[sp * L + cs.from[sp][r]];
                for (int r = 0; r < cs.nmv[sp]; r++) lb[sp * L + cs.from[sp][r]] = -1;
                for (int r = 0; r < cs.nmv[sp]; r++) lb[sp * L + cs.to[sp][r]] = mvl[r];
            }
            for (int q = 0; q < cs.nchg; q++) c[cs.chg[q]] = cs.cnew[q];
            ld += sh_ld; sg *= sh_sg; acc++;
        }
        __syncthreads();
    }
    for (int i = tid; i < L; i += nt) { cw[i] = c[i]; Fw[i] = Fm[i]; Fw[L + i] = Fs[i]; lw[i] = lb[i]; lw[L + i] = lb[L + i]; }
    if (tid == 0) { rng[w] = st; logdet[w] = ld; sign[w] = sg; nacc[w] += acc; }
}

// ------------------------------------------------------------------ child configurations (verifier cache)
// A child x' differs from a cached parent x on <= CMAX sites.  Particles that disappear from site f and appear
// at site t (same species, paired in site order) keep their label; every row whose site or coefficients change
// enters K.  ratio = det M (labelled), the ordered-basis sign gets (-1)^(same-species particles passed).

struct CodesN {
    const signed char *c; int n; const int *sites; const int *vals;
    __device__ __forceinline__ int operator()(int j) const {
        for (int q = 0; q < n; q++) if (sites[q] == j) return vals[q];
        return (int)c[j];
    }
};

__device__ void row_coefs_n(const Geo &g, const CodesN &C, int m, int s, real *coef) {
    const real *bm = g.b + m * NSH * 3;
    const real hs = g.b[g.L * (NSH * 3 + 1) + s];
    int cm = C(m);
    if (cm == 2) {
        coef[0] = 1;
        int tgt = s ? 1 : -1;
        for (int t = 0; t < NSH; t++) {
            int cj = C(g.shn[m * NSH + t]);
            coef[1 + t] = cj == 0 ? bm[t * 3 + 1] * hs : (cj == tgt ? bm[t * 3 + 2] * hs : (real)0);
        }
    } else {
        int near = 2 * s - 1;
        bool occ = false;
        for (int t = 0; t < NSH; t++) {
            int cj = C(g.shn[m * NSH + t]);
            if (cj == near) { occ = true; coef[1 + t] = bm[t * 3 + 0] * hs; }
            else coef[1 + t] = cj == 0 ? bm[t * 3 + 2] * hs : (real)0;
        }
        coef[0] = occ ? g.b[g.L * NSH * 3 + m] : (real)1;
    }
}

// Fills cs and h; returns k >= 0, or -1 (too many changed sites / rows, or particle numbers differ).
// *par gets the ordered-basis parity (0/1).  Warp-uniform result.
__device__ int child_rows_ov(const Geo &g, const signed char *cp, const short *lab,
                             ChildScratch &cs, HopScratch &h, int lane, int *par);

__device__ int child_rows(const Geo &g, const signed char *cp, const short *lab, const signed char *cc,
                          ChildScratch &cs, HopScratch &h, int lane, int *par) {
    const int L = g.L;
    int n = 0;
    for (int base = 0; base < L; base += 32) {
        int i = base + lane;
        bool d = i < L && cp[i] != cc[i];
        unsigned msk = __ballot_sync(FULL, d);
        if (d) {
            int r = n + __popc(msk & ((1u << lane) - 1));
            if (r < CMAX) { cs.chg[r] = i; cs.cnew[r] = cc[i]; }
        }
        n += __popc(msk);
    }
    __syncwarp();
    if (n > CMAX) return -1;
    if (lane == 0) cs.nchg = n;
    __syncwarp();
    return child_rows_ov(g, cp, lab, cs, h, lane, par);
}

// As child_rows, with the changed sites already in cs.nchg / cs.chg / cs.cnew.
__device__ int child_rows_ov(const Geo &g, const signed char *cp, const short *lab,
                             ChildScratch &cs, HopScratch &h, int lane, int *par) {
    const int L = g.L;
    const int n = cs.nchg;
    if (lane == 0) {
        for (int s = 0; s < 2; s++) {
            int nf = 0, nt = 0;
            for (int q = 0; q < n; q++) {
                int i = cs.chg[q];
                int hp = has_part(cp[i], s), hc = has_part(cs.cnew[q], s);
                if (hp && !hc) cs.from[s][nf++] = i;
                if (!hp && hc) cs.to[s][nt++] = i;
            }
            cs.nmv[s] = nf == nt ? nf : -1;
        }
    }
    __syncwarp();
    if (cs.nmv[0] < 0 || cs.nmv[1] < 0) return -1;
    // ordered-basis parity: move particles one by one, counting same-species particles strictly between.
    int p = 0;
    for (int s = 0; s < 2; s++)
        for (int q = 0; q < cs.nmv[s]; q++) {
            int f = cs.from[s][q], t = cs.to[s][q];
            int lo = min(f, t), hi = max(f, t);
            for (int j = lo + 1 + lane; j < hi; j += 32) {
                int occ = has_part(cp[j], s);
                for (int r = 0; r < q; r++) {
                    if (cs.from[s][r] == j) occ = 0;
                    if (cs.to[s][r] == j) occ = 1;
                }
                p += occ;
            }
        }
    for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(FULL, p, o);
    *par = p & 1;
    CodesN Cold{cp, 0, cs.chg, cs.cnew};
    CodesN Cnew{cp, n, cs.chg, cs.cnew};
    // candidate rows: (site, species) over changed sites and their shell neighbours
    const int ncand = 2 * n * (1 + NSH);
    int k = 0;
    for (int base = 0; base < ncand; base += 32) {
        int ci = base + lane;
        bool changed = false;
        int m = -1, sp = 0, label = -1;
        real cn[NSH + 1];
        if (ci < ncand) {
            sp = ci & 1;
            int slot = ci >> 1, q = slot / (1 + NSH), t = slot % (1 + NSH);
            m = t == 0 ? cs.chg[q] : g.shn[cs.chg[q] * NSH + t - 1];
            bool dup = false;
            for (int cj = sp; cj < ci; cj += 2) {
                int sl = cj >> 1, qq = sl / (1 + NSH), tt = sl % (1 + NSH);
                dup |= (tt == 0 ? cs.chg[qq] : g.shn[cs.chg[qq] * NSH + tt - 1]) == m;
            }
            if (!dup && has_part(Cnew(m), sp)) {
                int mold = m;
                for (int r = 0; r < cs.nmv[sp]; r++) if (cs.to[sp][r] == m) mold = cs.from[sp][r];
                label = lab[sp * L + mold];
                real co[NSH + 1];
                row_coefs_n(g, Cnew, m, sp, cn);
                row_coefs_n(g, Cold, mold, sp, co);
                changed = mold != m;
                for (int t2 = 0; t2 <= NSH; t2++) changed |= cn[t2] != co[t2];
            }
        }
        unsigned msk = __ballot_sync(FULL, changed);
        if (changed) {
            int r = k + __popc(msk & ((1u << lane) - 1));
            if (r < KMAX) {
                h.site[r] = m; h.spec[r] = sp; h.label[r] = label;
                for (int t2 = 0; t2 <= NSH; t2++) h.coef[r * (NSH + 1) + t2] = cn[t2];
            }
        }
        k += __popc(msk);
    }
    __syncwarp();
    return k > KMAX ? -1 : k;
}

__device__ real jastrow_dlog_n(const Geo &g, const real *Fm, const real *Fs, const signed char *cp,
                               const ChildScratch &cs) {
    const int L = g.L;
    real r = 0;
    for (int q = 0; q < cs.nchg; q++) {
        int i = cs.chg[q];
        real dmi = mval(cs.cnew[q]) - mval(cp[i]), dsi = sval(cs.cnew[q]) - sval(cp[i]);
        r += dmi * Fm[i] + dsi * Fs[i];
        for (int q2 = 0; q2 < cs.nchg; q2++) {
            int j = cs.chg[q2];
            real dmj = mval(cs.cnew[q2]) - mval(cp[j]), dsj = sval(cs.cnew[q2]) - sval(cp[j]);
            r += (real)0.5 * (dmi * dmj * g.lv[i * L + j] + dsi * dsj * g.lvz[i * L + j]);
        }
    }
    return r;
}

// One warp per child.  out_dlog = log|det M| + dlogJ, out_sg = sign(det M) * (-1)^parity, status: k or -1.
extern "C" __global__ void bf_child(const int *__restrict__ shn, const real *__restrict__ b,
                                    const real *__restrict__ lv, const real *__restrict__ lvz, int L,
                                    const signed char *__restrict__ pcodes, const short *__restrict__ plab,
                                    const real *__restrict__ PW, const real *__restrict__ PF,
                                    const int *__restrict__ pidx, const signed char *__restrict__ ccodes, int N,
                                    double *out_dlog, double *out_sg, int *status) {
    extern __shared__ __align__(16) char smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int i = blockIdx.x * nw + warp;
    if (i >= N) return;
    Geo g; g.L = L; g.shn = shn; g.b = b; g.lv = lv; g.lvz = lvz;
    const size_t hb = (sizeof(HopScratch) + sizeof(ChildScratch) + 15) & ~(size_t)15;
    HopScratch &h = *(HopScratch *)(smem + warp * hb);
    ChildScratch &cs = *(ChildScratch *)(smem + warp * hb + sizeof(HopScratch));
    const int p = pidx[i];
    const signed char *cp = pcodes + (size_t)p * L;
    int par;
    int k = child_rows(g, cp, plab + (size_t)p * 2 * L, ccodes + (size_t)i * L, cs, h, lane, &par);
    if (k < 0) { if (lane == 0) status[i] = -1; return; }
    const real *W = PW + (size_t)p * 2 * L * L;
    build_M(g, W, h, k, lane);
    real det = warp_det(h.M, k, lane);
    real dj = jastrow_dlog_n(g, PF + (size_t)p * 2 * L, PF + (size_t)p * 2 * L + L, cp, cs);
    if (lane == 0) {
        status[i] = det == (real)0 ? -1 : k;
        out_dlog[i] = log(fabs((double)det)) + (double)dj;
        out_sg[i] = ((det < 0) ^ par) ? -1.0 : 1.0;
    }
}

// One block per child: slot q <- child of slot p (q may equal p) by a rank-k Woodbury step.
// scratch per block: 2 * KMAX * L + 2L * KMAX reals.  status: k or -1 (caller falls back to scratch).
extern "C" __global__ void bf_child_commit(const int *__restrict__ shn, const real *__restrict__ b,
                                           const real *__restrict__ lv, const real *__restrict__ lvz, int L,
                                           signed char *codes, short *lab, real *PW, real *PF,
                                           const int *__restrict__ pidx, const int *__restrict__ qidx,
                                           const signed char *__restrict__ ccodes, int N, int *status,
                                           real *scratch) {
    extern __shared__ __align__(16) char smem[];
    const int i = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nt = blockDim.x;
    Geo g; g.L = L; g.shn = shn; g.b = b; g.lv = lv; g.lvz = lvz;
    HopScratch &h = *(HopScratch *)smem;
    ChildScratch &cs = *(ChildScratch *)(smem + sizeof(HopScratch));
    real *Minv = (real *)(smem + ((sizeof(HopScratch) + sizeof(ChildScratch) + 15) & ~(size_t)15));
    real *aug = Minv + KMAX * KMAX;
    __shared__ int sh_k;
    const int p = pidx[i], q = qidx[i];
    const signed char *cp = codes + (size_t)p * L;
    const signed char *cc = ccodes + (size_t)i * L;
    const real *Wp = PW + (size_t)p * 2 * L * L;
    real *Wq = PW + (size_t)q * 2 * L * L;
    if (warp == 0) {
        int par;
        int k = child_rows(g, cp, lab + (size_t)p * 2 * L, cc, cs, h, lane, &par);
        if (k >= 0) {
            build_M(g, Wp, h, k, lane);
            warp_inv(h.M, aug, Minv, k, lane);
        }
        if (lane == 0) { sh_k = k; status[i] = k; }
    }
    __syncthreads();
    const int k = sh_k;
    if (k < 0) return;
    real *Y = scratch + (size_t)i * (2 * KMAX * L + 2 * L * KMAX);
    real *X = Y + KMAX * L;
    real *Wk = X + KMAX * L;
    for (int idx = tid; idx < k * L; idx += nt) {
        int r = idx / L, col = idx % L;
        real a = 0;
        for (int t = 0; t <= NSH; t++) {
            real co = h.coef[r * (NSH + 1) + t];
            if (co != (real)0) a += co * Wp[(size_t)zrow(g, h.site[r], h.spec[r], t) * L + col];
        }
        if (col == h.label[r]) a -= 1;
        Y[idx] = a;
    }
    for (int idx = tid; idx < 2 * L * k; idx += nt) Wk[idx] = Wp[(size_t)(idx / k) * L + h.label[idx % k]];
    __syncthreads();
    for (int idx = tid; idx < k * L; idx += nt) {
        int r = idx / L, col = idx % L;
        real a = 0;
        for (int c2 = 0; c2 < k; c2++) a += Minv[r * KMAX + c2] * Y[c2 * L + col];
        X[idx] = a;
    }
    __syncthreads();
    for (int idx = tid; idx < 2 * L * L; idx += nt) {
        int r = idx / L, col = idx % L;
        real a = 0;
        for (int c2 = 0; c2 < k; c2++) a += Wk[r * k + c2] * X[c2 * L + col];
        Wq[idx] = Wp[idx] - a;
    }
    // Jastrow fields, labels, codes of the new slot (all reads of slot p's codes/labels happen before writes)
    real *Fp = PF + (size_t)p * 2 * L, *Fq = PF + (size_t)q * 2 * L;
    for (int j = tid; j < L; j += nt) {
        real fm = Fp[j], fs = Fp[L + j];
        for (int c2 = 0; c2 < cs.nchg; c2++) {
            int s2 = cs.chg[c2];
            fm += lv[j * L + s2] * (real)(mval(cs.cnew[c2]) - mval(cp[s2]));
            fs += lvz[j * L + s2] * (real)(sval(cs.cnew[c2]) - sval(cp[s2]));
        }
        Fq[j] = fm; Fq[L + j] = fs;
    }
    __syncthreads();
    short *lp = lab + (size_t)p * 2 * L, *lq = lab + (size_t)q * 2 * L;
    short mvl[2][CMAX];
    for (int s = 0; s < 2; s++)
        for (int r = 0; r < cs.nmv[s]; r++) mvl[s][r] = lp[s * L + cs.from[s][r]];
    __syncthreads();
    for (int j = tid; j < 2 * L; j += nt) lq[j] = lp[j];
    for (int j = tid; j < L; j += nt) codes[(size_t)q * L + j] = cc[j];
    __syncthreads();
    if (tid == 0)
        for (int s = 0; s < 2; s++) {
            for (int r = 0; r < cs.nmv[s]; r++) lq[s * L + cs.from[s][r]] = -1;
            for (int r = 0; r < cs.nmv[s]; r++) lq[s * L + cs.to[s][r]] = mvl[s][r];
        }
}

// Like bf_child_commit, but child i of slot pidx[i] is written to row i of separate arrays (dcodes, dlab, DW, DF).
extern "C" __global__ void bf_child_mat(const int *__restrict__ shn, const real *__restrict__ b,
                                           const real *__restrict__ lv, const real *__restrict__ lvz, int L,
                                           const signed char *__restrict__ codes, const short *__restrict__ lab,
                                           const real *__restrict__ PW, const real *__restrict__ PF,
                                           const int *__restrict__ pidx, signed char *dcodes, short *dlab,
                                           real *DW, real *DF,
                                           const signed char *__restrict__ ccodes, int N, int *status,
                                           real *scratch) {
    extern __shared__ __align__(16) char smem[];
    const int i = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nt = blockDim.x;
    Geo g; g.L = L; g.shn = shn; g.b = b; g.lv = lv; g.lvz = lvz;
    HopScratch &h = *(HopScratch *)smem;
    ChildScratch &cs = *(ChildScratch *)(smem + sizeof(HopScratch));
    real *Minv = (real *)(smem + ((sizeof(HopScratch) + sizeof(ChildScratch) + 15) & ~(size_t)15));
    real *aug = Minv + KMAX * KMAX;
    __shared__ int sh_k;
    const int p = pidx[i], q = i;
    const signed char *cp = codes + (size_t)p * L;
    const signed char *cc = ccodes + (size_t)i * L;
    const real *Wp = PW + (size_t)p * 2 * L * L;
    real *Wq = DW + (size_t)q * 2 * L * L;
    if (warp == 0) {
        int par;
        int k = child_rows(g, cp, lab + (size_t)p * 2 * L, cc, cs, h, lane, &par);
        if (k >= 0) {
            build_M(g, Wp, h, k, lane);
            warp_inv(h.M, aug, Minv, k, lane);
        }
        if (lane == 0) { sh_k = k; status[i] = k; }
    }
    __syncthreads();
    const int k = sh_k;
    if (k < 0) {                       // rejected: keep row i's codes/labels valid for a later bf_eloc over all rows
        for (int j = tid; j < L; j += nt) dcodes[(size_t)q * L + j] = cp[j];
        for (int j = tid; j < 2 * L; j += nt) dlab[(size_t)q * 2 * L + j] = lab[(size_t)p * 2 * L + j];
        return;
    }
    real *Y = scratch + (size_t)i * (2 * KMAX * L + 2 * L * KMAX);
    real *X = Y + KMAX * L;
    real *Wk = X + KMAX * L;
    for (int idx = tid; idx < k * L; idx += nt) {
        int r = idx / L, col = idx % L;
        real a = 0;
        for (int t = 0; t <= NSH; t++) {
            real co = h.coef[r * (NSH + 1) + t];
            if (co != (real)0) a += co * Wp[(size_t)zrow(g, h.site[r], h.spec[r], t) * L + col];
        }
        if (col == h.label[r]) a -= 1;
        Y[idx] = a;
    }
    for (int idx = tid; idx < 2 * L * k; idx += nt) Wk[idx] = Wp[(size_t)(idx / k) * L + h.label[idx % k]];
    __syncthreads();
    for (int idx = tid; idx < k * L; idx += nt) {
        int r = idx / L, col = idx % L;
        real a = 0;
        for (int c2 = 0; c2 < k; c2++) a += Minv[r * KMAX + c2] * Y[c2 * L + col];
        X[idx] = a;
    }
    __syncthreads();
    for (int idx = tid; idx < 2 * L * L; idx += nt) {
        int r = idx / L, col = idx % L;
        real a = 0;
        for (int c2 = 0; c2 < k; c2++) a += Wk[r * k + c2] * X[c2 * L + col];
        Wq[idx] = Wp[idx] - a;
    }
    // Jastrow fields, labels, codes of the new slot (all reads of slot p's codes/labels happen before writes)
    const real *Fp = PF + (size_t)p * 2 * L; real *Fq = DF + (size_t)q * 2 * L;
    for (int j = tid; j < L; j += nt) {
        real fm = Fp[j], fs = Fp[L + j];
        for (int c2 = 0; c2 < cs.nchg; c2++) {
            int s2 = cs.chg[c2];
            fm += lv[j * L + s2] * (real)(mval(cs.cnew[c2]) - mval(cp[s2]));
            fs += lvz[j * L + s2] * (real)(sval(cs.cnew[c2]) - sval(cp[s2]));
        }
        Fq[j] = fm; Fq[L + j] = fs;
    }
    __syncthreads();
    const short *lp = lab + (size_t)p * 2 * L; short *lq = dlab + (size_t)q * 2 * L;
    short mvl[2][CMAX];
    for (int s = 0; s < 2; s++)
        for (int r = 0; r < cs.nmv[s]; r++) mvl[s][r] = lp[s * L + cs.from[s][r]];
    __syncthreads();
    for (int j = tid; j < 2 * L; j += nt) lq[j] = lp[j];
    for (int j = tid; j < L; j += nt) dcodes[(size_t)q * L + j] = cc[j];
    __syncthreads();
    if (tid == 0)
        for (int s = 0; s < 2; s++) {
            for (int r = 0; r < cs.nmv[s]; r++) lq[s * L + cs.from[s][r]] = -1;
            for (int r = 0; r < cs.nmv[s]; r++) lq[s * L + cs.to[s][r]] = mvl[s][r];
        }
}

// ------------------------------------------------------------------ log-derivatives O_k (SR)
// d log|det A| / d A[r, c] = Ainv[c, r].  Row r (site m, species s) = sum_t coef[r,t] z[zrow(m,s,t)].
//   dz[a, :]              = sum_{(r,t): zrow = a} coef[r,t] AinvT[r, :]
//   d coef[r,t]           = W[zrow(m,s,t), r]      (W = z Ainv), mapped onto back_site[m,t,type] / b4[m].
// One warp per output row a = j + sL of dz; contributors are rows at j and at the shell neighbours of j.
extern "C" __global__ void bf_ok(const int *__restrict__ shn, const real *__restrict__ b, int L,
                                 const signed char *__restrict__ codes, const short *__restrict__ lab,
                                 const real *__restrict__ PW, const real *__restrict__ AinvT, int B,
                                 real *dz, double *dbs, double *db4) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int gw = blockIdx.x * nw + warp;
    if (gw >= B * 2 * L) return;
    const int w = gw / (2 * L), a = gw % (2 * L), s = a / L, j = a % L;
    Geo g; g.L = L; g.shn = shn; g.b = b;
    const signed char *cw = codes + (size_t)w * L;
    const short *lw = lab + (size_t)w * 2 * L;
    const real *W = PW + (size_t)w * 2 * L * L;
    const real *AT = AinvT + (size_t)w * L * L;
    Codes C{cw, -1, -1, 0, 0};
    const real hs = b[L * (NSH * 3 + 1) + s];
    real acc[16];                                           // L <= 512
    const int nc = (L + 31) / 32;
    for (int q = 0; q < nc && q < 16; q++) acc[q] = 0;
    for (int u = 0; u <= NSH; u++) {
        int m = u == 0 ? j : shn[j * NSH + u - 1];
        bool dup = false;
        for (int u2 = 1; u2 < u; u2++) dup |= shn[j * NSH + u2 - 1] == m;
        if (u > 0 && m == j) dup = true;
        if (dup || !has_part(cw[m], s)) continue;
        const int r = lw[s * L + m];
        real coef[NSH + 1];
        row_coefs(g, C, m, s, coef);
        const real wv = W[(size_t)a * L + r];
        int cm = cw[m];
        real cs = 0;
        for (int t = -1; t < NSH; t++) {
            if (t < 0 ? m != j : shn[m * NSH + t] != j) continue;
            cs += coef[t + 1];
            if (lane == 0) {
                if (t < 0) {
                    if (cm != 2) {                                  // coef[0] is b4 iff some neighbour matched
                        bool occ = false;
                        for (int t2 = 0; t2 < NSH; t2++) occ |= C(shn[m * NSH + t2]) == 2 * s - 1;
                        if (occ) atomicAdd(&db4[(size_t)w * L + m], (double)wv);
                    }
                } else {
                    int cj = C(j), type = -1;
                    if (cm == 2) type = cj == 0 ? 1 : (cj == (s ? 1 : -1) ? 2 : -1);
                    else type = cj == 2 * s - 1 ? 0 : (cj == 0 ? 2 : -1);
                    if (type >= 0) atomicAdd(&dbs[(((size_t)w * L + m) * NSH + t) * 3 + type], (double)(hs * wv));
                }
            }
        }
        if (cs != (real)0)
            for (int q = 0; q < nc; q++) {
                int c = q * 32 + lane;
                if (c < L) acc[q] += cs * AT[(size_t)r * L + c];
            }
    }
    for (int q = 0; q < nc; q++) {
        int c = q * 32 + lane;
        if (c < L) dz[((size_t)w * 2 * L + a) * L + c] = acc[q];
    }
}

// ------------------------------------------------------------------ E_loc of child configurations (Lanczos step)
// For a child x' of cached parent x (labels of x, moved particles keep theirs):
//   E_loc(x') = U D(x') + sum_{hops h of x'} tamp_s det_lab(x'+h | x) J(x'+h | x) / (det_lab(x' | x) J(x' | x)),
// every ratio a determinant of rows changed relative to x (compile with KMAX ~ 40).
// Ratios in the ordered (occupation) basis: det_lab * (-1)^par; a hop of x' carries tamp_s (-1)^(# same species between).
// out_r = psi(x')/psi(x) (ordered basis), out_he = (H psi)(x')/psi(x) = out_r * E_loc(x') (finite when psi(x') = 0),
// status: 0 or -1.
extern "C" __global__ void bf_child_eloc(const int *__restrict__ shn, const int *__restrict__ hn, int NH,
                                         const real *__restrict__ b, const real *__restrict__ lv,
                                         const real *__restrict__ lvz, real tamp0, real tamp1, real U, int L,
                                         const signed char *__restrict__ pcodes, const short *__restrict__ plab,
                                         const real *__restrict__ PW, const real *__restrict__ PF,
                                         const int *__restrict__ pidx, const signed char *__restrict__ ccodes,
                                         int N, double *out_e, double *out_r, double *out_he,
                                         int *status, const int *__restrict__ hcls,
                                         const int *__restrict__ ucls, int KC, double *out_hek) {
    extern __shared__ __align__(16) char smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int i = blockIdx.x * nw + warp;
    if (i >= N) return;
    Geo g; g.L = L; g.shn = shn; g.b = b; g.lv = lv; g.lvz = lvz;
    const size_t hb = (sizeof(HopScratch) + 2 * sizeof(ChildScratch) + 15) & ~(size_t)15;
    HopScratch &h = *(HopScratch *)(smem + warp * hb);
    ChildScratch &c0 = *(ChildScratch *)(smem + warp * hb + sizeof(HopScratch));
    ChildScratch &cs = *(ChildScratch *)(smem + warp * hb + sizeof(HopScratch) + sizeof(ChildScratch));
    const int p = pidx[i];
    const signed char *cp = pcodes + (size_t)p * L;
    const signed char *cc = ccodes + (size_t)i * L;
    const short *lb = plab + (size_t)p * 2 * L;
    const real *W = PW + (size_t)p * 2 * L * L;
    const real *Fm = PF + (size_t)p * 2 * L, *Fs = Fm + L;
    int par;
    int k = child_rows(g, cp, lb, cc, c0, h, lane, &par);
    if (k < 0 || c0.nchg > CMAX - 2) { if (lane == 0) status[i] = -1; return; }
    build_M(g, W, h, k, lane);
    const real r1 = warp_det(h.M, k, lane) * (par ? (real)-1 : (real)1) * exp(jastrow_dlog_n(g, Fm, Fs, cp, c0));
    int D = 0;
    for (int j = lane; j < L; j += 32) D += cc[j] == 1;
    for (int o = 16; o > 0; o >>= 1) D += __shfl_xor_sync(FULL, D, o);
    real e = 0;
    bool bad = false;
    double *hek = out_hek ? out_hek + (size_t)i * KC : 0;      // per-class r1 * E_loc,k(child)
    if (hek) {
        for (int q = lane; q < KC; q += 32) hek[q] = 0;
        __syncwarp();
        if (lane == 0)
            for (int j = 0; j < L; j++)
                if (cc[j] == 1) hek[ucls[j]] += (double)U * (double)r1;
    }
    for (int hop = 0; hop < 2 * L * NH; hop++) {
        int s = hop / (L * NH), a = (hop / NH) % L, d = hop % NH;
        int bs = hn[a * NH + d];
        if (bs < 0) continue;
        int ca = cc[a], cb = cc[bs];
        if (!has_part(ca, s) || has_part(cb, s)) continue;
        if (lane == 0) {
            int n = 0;
            for (int q = 0; q < c0.nchg; q++)
                if (c0.chg[q] != a && c0.chg[q] != bs) { cs.chg[n] = c0.chg[q]; cs.cnew[n] = c0.cnew[q]; n++; }
            int na = c_remove(ca, s), nb = c_add(cb, s);
            if (na != cp[a]) { cs.chg[n] = a; cs.cnew[n] = na; n++; }
            if (nb != cp[bs]) { cs.chg[n] = bs; cs.cnew[n] = nb; n++; }
            cs.nchg = n;
        }
        __syncwarp();
        int k2 = child_rows_ov(g, cp, lb, cs, h, lane, &par);
        if (k2 < 0) { bad = true; break; }
        build_M(g, W, h, k2, lane);
        real det = warp_det(h.M, k2, lane);
        int nbt = 0;                                       // JW: same-species particles strictly between
        for (int j = min(a, bs) + 1 + lane; j < max(a, bs); j += 32) nbt += has_part(cc[j], s);
        for (int o = 16; o > 0; o >>= 1) nbt += __shfl_xor_sync(FULL, nbt, o);
        real sg = ((nbt + par) & 1) ? (real)-1 : (real)1;
        real term = (s ? tamp1 : tamp0) * sg * det * exp(jastrow_dlog_n(g, Fm, Fs, cp, cs));
        e += term;
        if (hek && lane == 0) hek[hcls[hop]] += (double)term;
    }
    if (lane == 0) {
        status[i] = bad ? -1 : 0;
        out_e[i] = (double)(e / r1) + (double)U * D;
        out_r[i] = (double)r1;
        out_he[i] = (double)e + (double)U * D * (double)r1;
    }
}

extern "C" __global__ void bf_child_eloc_part(const int *__restrict__ shn, const int *__restrict__ hn, int NH,
                                         const real *__restrict__ b, const real *__restrict__ lv,
                                         const real *__restrict__ lvz, real tamp0, real tamp1, real U, int L,
                                         const signed char *__restrict__ pcodes, const short *__restrict__ plab,
                                         const real *__restrict__ PW, const real *__restrict__ PF,
                                         const int *__restrict__ pidx, const signed char *__restrict__ ccodes,
                                         int N, int S, double *part_e, double *out_r, int *out_d,
                                         int *status) {
    extern __shared__ __align__(16) char smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int gw = blockIdx.x * nw + warp, i = gw / S, si = gw % S;
    if (i >= N) return;
    Geo g; g.L = L; g.shn = shn; g.b = b; g.lv = lv; g.lvz = lvz;
    const size_t hb = (sizeof(HopScratch) + 2 * sizeof(ChildScratch) + 15) & ~(size_t)15;
    HopScratch &h = *(HopScratch *)(smem + warp * hb);
    ChildScratch &c0 = *(ChildScratch *)(smem + warp * hb + sizeof(HopScratch));
    ChildScratch &cs = *(ChildScratch *)(smem + warp * hb + sizeof(HopScratch) + sizeof(ChildScratch));
    const int p = pidx[i];
    const signed char *cp = pcodes + (size_t)p * L;
    const signed char *cc = ccodes + (size_t)i * L;
    const short *lb = plab + (size_t)p * 2 * L;
    const real *W = PW + (size_t)p * 2 * L * L;
    const real *Fm = PF + (size_t)p * 2 * L, *Fs = Fm + L;
    int par;
    int k = child_rows(g, cp, lb, cc, c0, h, lane, &par);
    if (k < 0 || c0.nchg > CMAX - 2) { if (lane == 0) status[gw] = -1; return; }
    if (si == 0) {
        build_M(g, W, h, k, lane);
        const real r1 = warp_det(h.M, k, lane) * (par ? (real)-1 : (real)1) * exp(jastrow_dlog_n(g, Fm, Fs, cp, c0));
        int D = 0;
        for (int j = lane; j < L; j += 32) D += cc[j] == 1;
        for (int o = 16; o > 0; o >>= 1) D += __shfl_xor_sync(FULL, D, o);
        if (lane == 0) { out_r[i] = (double)r1; out_d[i] = D; }
    }
    real e = 0;
    bool bad = false;
    for (int hop = si; hop < 2 * L * NH; hop += S) {
        int s = hop / (L * NH), a = (hop / NH) % L, d = hop % NH;
        int bs = hn[a * NH + d];
        if (bs < 0) continue;
        int ca = cc[a], cb = cc[bs];
        if (!has_part(ca, s) || has_part(cb, s)) continue;
        if (lane == 0) {
            int n = 0;
            for (int q = 0; q < c0.nchg; q++)
                if (c0.chg[q] != a && c0.chg[q] != bs) { cs.chg[n] = c0.chg[q]; cs.cnew[n] = c0.cnew[q]; n++; }
            int na = c_remove(ca, s), nb = c_add(cb, s);
            if (na != cp[a]) { cs.chg[n] = a; cs.cnew[n] = na; n++; }
            if (nb != cp[bs]) { cs.chg[n] = bs; cs.cnew[n] = nb; n++; }
            cs.nchg = n;
        }
        __syncwarp();
        int k2 = child_rows_ov(g, cp, lb, cs, h, lane, &par);
        if (k2 < 0) { bad = true; break; }
        build_M(g, W, h, k2, lane);
        real det = warp_det(h.M, k2, lane);
        int nbt = 0;                                       // JW: same-species particles strictly between
        for (int j = min(a, bs) + 1 + lane; j < max(a, bs); j += 32) nbt += has_part(cc[j], s);
        for (int o = 16; o > 0; o >>= 1) nbt += __shfl_xor_sync(FULL, nbt, o);
        real sg = ((nbt + par) & 1) ? (real)-1 : (real)1;
        e += (s ? tamp1 : tamp0) * sg * det * exp(jastrow_dlog_n(g, Fm, Fs, cp, cs));
    }
    if (lane == 0) {
        status[gw] = bad ? -1 : 0;
        part_e[gw] = (double)e;
    }
}
