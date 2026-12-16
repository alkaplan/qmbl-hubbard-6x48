// Warp-per-walker VMC kernels for the Hubbard model with a Slater-Jastrow state
//   psi(x) = det(Phi_up[R_up,:]) det(Phi_dn[R_dn,:]) exp(-1/2 n.V.n - g D)
// Electrons are labelled (first quantization), so hop ratios need no fermion sign.
// Compile-time: REAL (float/double), NMAX (max electrons per spin, <= 32).

#ifndef REAL
#define REAL double
#endif
#ifndef NMAX
#define NMAX 32
#endif
typedef REAL real;
#define HUGE_VAL_D __longlong_as_double(0x7ff0000000000000ULL)

#define FULL 0xffffffffu

__device__ __forceinline__ unsigned long long splitmix(unsigned long long &s) {
    s += 0x9E3779B97F4A7C15ULL;
    unsigned long long z = s;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
__device__ __forceinline__ double urand(unsigned long long &s) {
    return (double)(splitmix(s) >> 11) * (1.0 / 9007199254740992.0);
}
__device__ __forceinline__ int irand(unsigned long long &s, int n) {
    return (int)((splitmix(s) >> 32) % (unsigned long long)n);
}

__device__ __forceinline__ real warp_sum(real v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}

// Gauss-Jordan inverse of the N x N left block of M (N x 2N, ld = 2*NMAX, right
// block preset to identity). Lane c owns columns c and c+32. Partial pivoting.
__device__ void gj_invert(real *M, real *fcol, int N, int lane, double &logdet, int &sgn) {
    const int ld = 2 * NMAX;
    double la = 0.0; int sg = 1;
    for (int p = 0; p < N; p++) {
        real best = -1; int bi = p;
        if (lane >= p && lane < N) { best = fabs(M[lane * ld + p]); bi = lane; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            real ob = __shfl_xor_sync(FULL, best, o);
            int oi = __shfl_xor_sync(FULL, bi, o);
            if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
        }
        if (bi != p) {
            for (int c = lane; c < 2 * N; c += 32) {
                int cc = c < N ? c : c - N + NMAX;
                real t = M[p * ld + cc]; M[p * ld + cc] = M[bi * ld + cc]; M[bi * ld + cc] = t;
            }
            sg = -sg;
        }
        __syncwarp();
        real piv = M[p * ld + p];
        if (piv == (real)0) { logdet = -HUGE_VAL_D; sgn = 0; return; }
        la += log(fabs((double)piv));
        if (piv < 0) sg = -sg;
        if (lane < N) fcol[lane] = M[lane * ld + p];
        __syncwarp();
        real inv = (real)1 / piv;
        for (int c = lane; c < 2 * N; c += 32) {
            int cc = c < N ? c : c - N + NMAX;
            real mp = M[p * ld + cc] * inv;
            for (int i = 0; i < N; i++)
                if (i != p) M[i * ld + cc] -= fcol[i] * mp;
            M[p * ld + cc] = mp;
        }
        __syncwarp();
    }
    logdet = la; sgn = sg;
}

struct WarpState {
    real *M;       // NMAX x 2NMAX scratch
    real *Ainv;    // [2][NMAX][NMAX]
    real *T;       // [L]  (V n)_i
    real *wv;      // [NMAX]
    real *cv;      // [NMAX]
    int *occ;      // [2][L] electron label or -1
    int *pos;      // [2][NMAX]
};

__device__ __forceinline__ size_t warp_smem_bytes(int L) {
    size_t r = sizeof(real) * (size_t)(NMAX * 2 * NMAX + 2 * NMAX * NMAX + L + 2 * NMAX);
    size_t i = sizeof(int) * (size_t)(2 * L + 2 * NMAX);
    return (r + i + 15) & ~(size_t)15;
}

__device__ WarpState carve(char *base, int L) {
    WarpState s;
    real *r = (real *)base;
    s.M = r; r += NMAX * 2 * NMAX;
    s.Ainv = r; r += 2 * NMAX * NMAX;
    s.T = r; r += L;
    s.wv = r; r += NMAX;
    s.cv = r; r += NMAX;
    int *ip = (int *)r;
    s.occ = ip; ip += 2 * L;
    s.pos = ip;
    return s;
}

// Builds occ, T and both inverses from global positions. Returns log|psi|, sign.
__device__ void setup_walker(WarpState &s, const real *__restrict__ phi, const real *__restrict__ V,
                             real g, const int *gpos, int L, int Nup, int Ndn, int lane,
                             double &logabs, int &sign) {
    for (int i = lane; i < 2 * L; i += 32) s.occ[i] = -1;
    __syncwarp();
    for (int k = lane; k < Nup; k += 32) { int a = gpos[k]; s.pos[k] = a; s.occ[a] = k; }
    for (int k = lane; k < Ndn; k += 32) { int a = gpos[NMAX + k]; s.pos[NMAX + k] = a; s.occ[L + a] = k; }
    __syncwarp();
    real jv = 0;  // -1/2 n V n - g D, accumulated per lane
    for (int i = lane; i < L; i += 32) {
        real acc = 0;
        for (int j = 0; j < L; j++) {
            int nj = (s.occ[j] >= 0) + (s.occ[L + j] >= 0);
            if (nj) acc += V[i * L + j] * (real)nj;
        }
        s.T[i] = acc;
        int ni = (s.occ[i] >= 0) + (s.occ[L + i] >= 0);
        jv += -(real)0.5 * (real)ni * acc - (ni == 2 ? g : (real)0);
    }
    jv = warp_sum(jv);
    double la = (double)jv; int sg = 1;
    for (int sigma = 0; sigma < 2; sigma++) {
        int N = sigma ? Ndn : Nup;
        if (N == 0) continue;
        const real *ph = phi + (size_t)sigma * L * NMAX;
        for (int idx = lane; idx < N * N; idx += 32) {
            int k = idx / N, l = idx % N;
            s.M[k * 2 * NMAX + l] = ph[s.pos[sigma * NMAX + k] * NMAX + l];
            s.M[k * 2 * NMAX + NMAX + l] = (k == l) ? (real)1 : (real)0;
        }
        __syncwarp();
        double ld; int sgs;
        gj_invert(s.M, s.wv, N, lane, ld, sgs);
        la += ld; sg *= sgs;
        real *Ai = s.Ainv + sigma * NMAX * NMAX;
        for (int idx = lane; idx < N * N; idx += 32) {
            int l = idx / N, m = idx % N;
            Ai[l * NMAX + m] = s.M[l * 2 * NMAX + NMAX + m];
        }
        __syncwarp();
    }
    logabs = la; sign = sg;
}

__device__ int do_sweep(WarpState &s, const real *__restrict__ phi, const real *__restrict__ V, real g,
                         const int *__restrict__ nbr, int L, int Z, int Nup, int Ndn, int nsteps,
                         unsigned long long &st, int lane, double &logabs, int &sign) {
    const int Ne = Nup + Ndn;
    int nacc = 0;
    for (int step = 0; step < nsteps; step++) {
        int e = irand(st, Ne);
        int d = irand(st, Z);
        double u = urand(st);
        int sigma = e < Nup ? 0 : 1;
        int k = sigma ? e - Nup : e;
        int N = sigma ? Ndn : Nup;
        int a = s.pos[sigma * NMAX + k];
        int b = nbr[a * Z + d];
        if (b < 0 || s.occ[sigma * L + b] >= 0) continue;
        real *Ai = s.Ainv + sigma * NMAX * NMAX;
        const real *pb = phi + ((size_t)sigma * L + b) * NMAX;
        real R = warp_sum(lane < N ? pb[lane] * Ai[lane * NMAX + k] : (real)0);
        real dV = s.T[b] - s.T[a] + (real)0.5 * (V[a * L + a] + V[b * L + b]) - V[a * L + b];
        int dd = (s.occ[(1 - sigma) * L + b] >= 0) - (s.occ[(1 - sigma) * L + a] >= 0);
        real lj = -dV - g * (real)dd;
        double p = (double)R * (double)R * exp(2.0 * (double)lj);
        if (!(u < p)) continue;
        logabs += log(fabs((double)R)) + (double)lj;
        if (R < (real)0) sign = -sign;
        if (lane < N) {
            real acc = 0;
            for (int l = 0; l < N; l++) acc += pb[l] * Ai[l * NMAX + lane];
            s.wv[lane] = acc;
            s.cv[lane] = Ai[lane * NMAX + k];
        }
        __syncwarp();
        real invR = (real)1 / R;
        for (int idx = lane; idx < N * N; idx += 32) {
            int l = idx / N, j = idx % N;
            Ai[l * NMAX + j] -= s.cv[l] * (s.wv[j] - (j == k ? (real)1 : (real)0)) * invR;
        }
        for (int i = lane; i < L; i += 32) s.T[i] += V[i * L + b] - V[i * L + a];
        __syncwarp();
        if (lane == 0) {
            s.occ[sigma * L + a] = -1;
            s.occ[sigma * L + b] = k;
            s.pos[sigma * NMAX + k] = b;
        }
        nacc++;
        __syncwarp();
    }
    return nacc;
}

// Local energy, occupations and (optionally) dlogpsi/dPhi of the walker held in s.
// Hamiltonian: sum_{a, d} h[a,d] c^dag_{hnbr[a,d]} c_a (both spins) + U sum_i n_iup n_idn.
__device__ void do_measure(WarpState &s, const real *__restrict__ phi, const real *__restrict__ V, real g,
                           const int *__restrict__ hnbr, const real *__restrict__ hamp,
                           int L, int ZH, int Nup, int Ndn, real U, int w, int lane,
                           double logabs, int sign,
                           real *eloc, double *logpsi, int *sign_out, signed char *occ_out, real *dphi) {
    real ek = 0;
    const int Ne = Nup + Ndn;
    for (int it = lane; it < Ne * ZH; it += 32) {
        int e = it / ZH, d = it % ZH;
        int sigma = e < Nup ? 0 : 1;
        int k = sigma ? e - Nup : e;
        int N = sigma ? Ndn : Nup;
        int a = s.pos[sigma * NMAX + k];
        int b = hnbr[a * ZH + d];
        if (b < 0 || s.occ[sigma * L + b] >= 0) continue;
        const real *Ai = s.Ainv + sigma * NMAX * NMAX;
        const real *pb = phi + ((size_t)sigma * L + b) * NMAX;
        real R = 0;
        for (int l = 0; l < N; l++) R += pb[l] * Ai[l * NMAX + k];
        real dV = s.T[b] - s.T[a] + (real)0.5 * (V[a * L + a] + V[b * L + b]) - V[a * L + b];
        int dd = (s.occ[(1 - sigma) * L + b] >= 0) - (s.occ[(1 - sigma) * L + a] >= 0);
        ek += hamp[a * ZH + d] * R * (real)exp((double)(-dV - g * (real)dd));
    }
    ek = warp_sum(ek);
    int D = 0;
    for (int i = lane; i < L; i += 32) {
        int u = s.occ[i] >= 0, dn = s.occ[L + i] >= 0;
        D += u & dn;
        occ_out[(size_t)w * 2 * L + i] = (signed char)u;
        occ_out[(size_t)w * 2 * L + L + i] = (signed char)dn;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) D += __shfl_xor_sync(FULL, D, o);
    if (dphi) {
        // dlog psi / dPhi_sigma[i, l] = Ainv_sigma[l, k] if electron k sits on i, else 0.
        real *out = dphi + (size_t)w * 2 * L * NMAX;
        for (int idx = lane; idx < 2 * L * NMAX; idx += 32) {
            int sigma = idx / (L * NMAX);
            int rem = idx % (L * NMAX);
            int i = rem / NMAX, l = rem % NMAX;
            int k = s.occ[sigma * L + i];
            int N = sigma ? Ndn : Nup;
            out[idx] = (k >= 0 && l < N) ? s.Ainv[sigma * NMAX * NMAX + l * NMAX + k] : (real)0;
        }
    }
    // Determinant rows are in electron-label order; convert the sign to site order (occupation basis).
    int inv = 0;
    for (int e = lane; e < Ne; e += 32) {
        int sigma = e < Nup ? 0 : 1;
        int k = sigma ? e - Nup : e;
        int N = sigma ? Ndn : Nup;
        int pk = s.pos[sigma * NMAX + k];
        for (int l = k + 1; l < N; l++) inv += s.pos[sigma * NMAX + l] < pk;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) inv += __shfl_xor_sync(FULL, inv, o);
    if (inv & 1) sign = -sign;
    if (lane == 0) {
        eloc[w] = ek + U * (real)D;
        logpsi[w] = logabs;
        sign_out[w] = sign;
    }
}

#define WARP_PROLOGUE                                                   \
    extern __shared__ __align__(16) char smem[];                        \
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;         \
    const int wpb = blockDim.x >> 5;                                    \
    const int w = blockIdx.x * wpb + warp;                              \
    if (w >= B) return;                                                 \
    WarpState s = carve(smem + warp * warp_smem_bytes(L), L);

__device__ void store_walker(const WarpState &s, int *gpos, int Nup, int Ndn, int lane) {
    for (int k = lane; k < Nup; k += 32) gpos[k] = s.pos[k];
    for (int k = lane; k < Ndn; k += 32) gpos[NMAX + k] = s.pos[NMAX + k];
}

// nsteps single-electron nearest-neighbour Metropolis moves per walker.
extern "C" __global__ void sj_sweep(const real *__restrict__ phi, const real *__restrict__ V, real g,
                                    const int *__restrict__ nbr, int L, int Z, int Nup, int Ndn,
                                    int *pos, unsigned long long *rng, int B, int nsteps,
                                    int *acc_count) {
    WARP_PROLOGUE
    int *gpos = pos + (size_t)w * 2 * NMAX;
    double logabs; int sign;
    setup_walker(s, phi, V, g, gpos, L, Nup, Ndn, lane, logabs, sign);
    unsigned long long st = rng[w];
    int nacc = do_sweep(s, phi, V, g, nbr, L, Z, Nup, Ndn, nsteps, st, lane, logabs, sign);
    store_walker(s, gpos, Nup, Ndn, lane);
    if (lane == 0) { rng[w] = st; acc_count[w] += nacc; }
}

extern "C" __global__ void sj_measure(const real *__restrict__ phi, const real *__restrict__ V, real g,
                                      const int *__restrict__ hnbr, const real *__restrict__ hamp,
                                      int L, int ZH, int Nup, int Ndn, real U,
                                      const int *pos, int B,
                                      real *eloc, double *logpsi, int *sign_out,
                                      signed char *occ_out, real *dphi) {
    WARP_PROLOGUE
    double logabs; int sign;
    setup_walker(s, phi, V, g, pos + (size_t)w * 2 * NMAX, L, Nup, Ndn, lane, logabs, sign);
    do_measure(s, phi, V, g, hnbr, hamp, L, ZH, Nup, Ndn, U, w, lane, logabs, sign,
               eloc, logpsi, sign_out, occ_out, dphi);
}

// Fused: sweep then measure, reusing the Sherman-Morrison-updated inverse (one O(N^3) setup).
extern "C" __global__ void sj_sweep_measure(const real *__restrict__ phi, const real *__restrict__ V, real g,
                                            const int *__restrict__ nbr, int Z,
                                            const int *__restrict__ hnbr, const real *__restrict__ hamp,
                                            int L, int ZH, int Nup, int Ndn, real U,
                                            int *pos, unsigned long long *rng, int B, int nsteps,
                                            int *acc_count,
                                            real *eloc, double *logpsi, int *sign_out,
                                            signed char *occ_out, real *dphi) {
    WARP_PROLOGUE
    int *gpos = pos + (size_t)w * 2 * NMAX;
    double logabs; int sign;
    setup_walker(s, phi, V, g, gpos, L, Nup, Ndn, lane, logabs, sign);
    unsigned long long st = rng[w];
    int nacc = do_sweep(s, phi, V, g, nbr, L, Z, Nup, Ndn, nsteps, st, lane, logabs, sign);
    store_walker(s, gpos, Nup, Ndn, lane);
    if (lane == 0) { rng[w] = st; acc_count[w] += nacc; }
    do_measure(s, phi, V, g, hnbr, hamp, L, ZH, Nup, Ndn, U, w, lane, logabs, sign,
               eloc, logpsi, sign_out, occ_out, dphi);
}

// Batched sign/log|det| of n x n matrices (n <= 32), one warp per matrix, LU with
// partial pivoting. Accumulates in REAL; input type IN_T may be lower precision.
#ifndef IN_T
#define IN_T REAL
#endif
extern "C" __global__ void batched_slogdet(const IN_T *__restrict__ A, int n, long long B,
                                           real *sign_out, real *logabs_out) {
    extern __shared__ __align__(16) char smem[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int wpb = blockDim.x >> 5;
    real *M = (real *)smem + warp * (n * n + n);
    real *fc = M + n * n;
    for (long long m = (long long)blockIdx.x * wpb + warp; m < B; m += (long long)gridDim.x * wpb) {
        const IN_T *src = A + m * n * n;
        for (int idx = lane; idx < n * n; idx += 32) M[idx] = (real)src[idx];
        __syncwarp();
        double la = 0.0; int sg = 1;
        for (int p = 0; p < n; p++) {
            real best = -1; int bi = p;
            if (lane >= p && lane < n) { best = fabs(M[lane * n + p]); bi = lane; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                real ob = __shfl_xor_sync(FULL, best, o);
                int oi = __shfl_xor_sync(FULL, bi, o);
                if (ob > best || (ob == best && oi < bi)) { best = ob; bi = oi; }
            }
            if (bi != p) {
                if (lane >= p && lane < n) {
                    real t = M[p * n + lane]; M[p * n + lane] = M[bi * n + lane]; M[bi * n + lane] = t;
                }
                sg = -sg;
            }
            __syncwarp();
            real piv = M[p * n + p];
            if (piv == (real)0) { sg = 0; la = -HUGE_VAL_D; break; }
            la += log(fabs((double)piv));
            if (piv < 0) sg = -sg;
            if (lane < n) fc[lane] = M[lane * n + p];
            __syncwarp();
            if (lane > p && lane < n) {
                real mp = M[p * n + lane] / piv;
                for (int i = p + 1; i < n; i++) M[i * n + lane] -= fc[i] * mp;
            }
            __syncwarp();
        }
        if (lane == 0) { sign_out[m] = (real)sg; logabs_out[m] = (real)la; }
        __syncwarp();
    }
}
