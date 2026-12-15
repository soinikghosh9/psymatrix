"""Eigenmodes of thin (Kirchhoff) plates with free edges, for Psymatrix's physical plate model.

Square plate, all edges free: Rayleigh-Ritz on [-1, 1]^2 with a tensor Legendre basis. Free edges are natural
boundary conditions, so the complete polynomial basis needs no constraint, and Ritz eigenvalues converge from above.
Circular plate, free edge: the exact solution w = [J_n(kr) + C I_n(kr)] cos(n theta), with k from the free-edge
frequency equation (radial bending moment and Kirchhoff effective shear both zero at r = a).

Eigenvalues are reported as Leissa's frequency parameter lambda = omega a^2 sqrt(rho h / D), with a = side length
(square) or radius (circle), so they can be compared with Leissa, Vibration of Plates (NASA SP-160, 1969).

Writes app/public/plates/{square,circle}.bin + plates.json, and tools/plate_validation.json.
Run:  py tools/plate_modes.py
"""
import json
import os
import sys

import numpy as np
from numpy.polynomial import legendre as L
from scipy import linalg, optimize, special

NU = 0.3
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'app', 'public', 'plates')


# ------------------------------------------------------------------ square, free edges (Ritz, Legendre basis)
def legendre_mats(P):
    """1D integrals over [-1, 1] of products of Legendre polynomials and their derivatives (exact Gauss quadrature)."""
    x, w = L.leggauss(P + 4)
    V = np.zeros((3, P, x.size))
    for i in range(P):
        c = np.zeros(i + 1); c[i] = 1
        V[0, i] = L.legval(x, c)
        V[1, i] = L.legval(x, L.legder(c, 1)) if i >= 1 else 0
        V[2, i] = L.legval(x, L.legder(c, 2)) if i >= 2 else 0
    I = lambda a, b: (V[a] * w) @ V[b].T
    return I(0, 0), I(1, 1), I(2, 2), I(2, 0)


def square_modes(P, nu=NU):
    D0, D1, D2, D20 = legendre_mats(P)
    K = (np.kron(D2, D0) + np.kron(D0, D2) + nu * (np.kron(D20, D20.T) + np.kron(D20.T, D20))
         + 2 * (1 - nu) * np.kron(D1, D1))
    M = np.kron(D0, D0)
    lam2, vec = linalg.eigh(K, M)  # lam2 = omega^2 rho h / D on a plate of side 2; vec is M-orthonormal
    lam2 = np.clip(lam2, 0, None)
    leissa = 4.0 * np.sqrt(lam2)  # lambda = omega a^2 sqrt(rho h/D), a = 2
    return leissa, vec.T.reshape(-1, P, P)  # coefficient a_ij of P_i(x) P_j(y)


# ------------------------------------------------------------------ circle, free edge (exact)
def circle_det(k, n, nu=NU):
    """Free-edge frequency determinant at r = a = 1 for w = A J_n(kr) + C I_n(kr)."""
    J, Jp = special.jv(n, k), special.jvp(n, k, 1)
    Jpp, Jppp = special.jvp(n, k, 2), special.jvp(n, k, 3)
    I, Ip = special.iv(n, k), special.ivp(n, k, 1)
    Ipp, Ippp = special.ivp(n, k, 2), special.ivp(n, k, 3)
    # radial moment  M_r ~ w_rr + nu (w_r / r - n^2 w / r^2)
    mJ = k * k * Jpp + nu * (k * Jp - n * n * J)
    mI = k * k * Ipp + nu * (k * Ip - n * n * I)
    # effective shear V_r ~ d/dr(lap w) + (1 - nu) n^2 / r^2 (w / r - w_r)   (from Q_r + (1/r) dM_rt/dtheta)
    # lap(J_n(kr) cos) = -k^2 J_n cos ; lap(I_n(kr) cos) = +k^2 I_n cos
    vJ = -k ** 3 * Jp + (1 - nu) * n * n * (J - k * Jp)
    vI = k ** 3 * Ip + (1 - nu) * n * n * (I - k * Ip)
    return mJ * vI - mI * vJ, (mJ, mI)


def circle_modes(n_max=44, k_max=64.0, nu=NU, nr=1024):
    r = np.linspace(0, 1, nr)
    modes = []
    for n in range(n_max + 1):
        ks = np.linspace(0.05, k_max, 6000)
        # scale the determinant by I_n(k) to keep it O(1) (I_n grows like e^k)
        d = np.array([circle_det(k, n, nu)[0] / special.iv(n, k) for k in ks])
        for i in np.nonzero(np.sign(d[:-1]) != np.sign(d[1:]))[0]:
            f = lambda k: circle_det(k, n, nu)[0] / special.iv(n, k)
            k = optimize.brentq(f, ks[i], ks[i + 1], xtol=1e-12)
            mJ, mI = circle_det(k, n, nu)[1]
            C = -mJ / mI
            R = special.jv(n, k * r) + C * special.iv(n, k * r)
            modes.append((n, k * k, R))
    # rigid-body modes: translation (n = 0) and tilt (n = 1); lambda = 0
    modes.append((0, 0.0, np.ones(nr)))
    modes.append((1, 0.0, r.copy()))
    # complete set: every mode below the first mode of order n_max + 1 (whose lambda exceeds that of order n_max)
    lam_cut = min((m[1] for m in modes if m[0] == n_max), default=k_max ** 2)
    modes = [m for m in modes if m[1] < lam_cut]
    out = []
    for n, lam, R in sorted(modes, key=lambda m: m[1]):
        # mass-normalise: integral of phi^2 over the unit disk = 1  (angular integral = 2 pi for n = 0, pi otherwise)
        ang = 2 * np.pi if n == 0 else np.pi
        norm = np.sqrt(ang * np.trapezoid(R * R * r, r))
        out.append((n, lam, R / norm))
    return out


def count_nodal_circles(R):
    s = np.sign(R[5:-5])
    return int(np.sum(s[:-1] * s[1:] < 0))


# ------------------------------------------------------------------ main
def main():
    os.makedirs(OUT, exist_ok=True)
    report = {'nu': NU}

    # convergence of the square-plate Ritz solution
    P_lo, P_hi = 32, 44
    lam_lo, _ = square_modes(P_lo)
    lam_hi, coef = square_modes(P_hi)
    elastic_hi = lam_hi[3:]
    elastic_lo = lam_lo[3:]
    n_cmp = min(elastic_lo.size, 400)
    rel = np.abs(elastic_lo[:n_cmp] - elastic_hi[:n_cmp]) / elastic_hi[:n_cmp]
    # keep modes whose eigenvalue moved < 0.2 % between P = 32 and P = 44 (converged); stop at the first that did not
    keep = int(np.argmax(rel > 2e-3)) if np.any(rel > 2e-3) else n_cmp
    n_sq = 3 + keep
    print(f'square: rigid {lam_hi[:3].round(6)}, {keep} converged elastic modes up to lambda = {elastic_hi[keep - 1]:.1f}')

    # Leissa (1969) / Gorman free square plate, nu = 0.3, lambda = omega a^2 sqrt(rho h / D). Recalled from the
    # literature, not re-read from the source here: treat as a cross-check, not ground truth.
    leissa_sq = [13.468, 19.596, 24.270, 34.801, 34.801, 61.093, 61.093, 63.686, 69.294]
    report['square'] = {
        'P': P_hi, 'modes': n_sq, 'lambda_max': float(elastic_hi[keep - 1]),
        'first12': elastic_hi[:12].round(3).tolist(),
        'leissa_recalled': leissa_sq,
        'rel_err_vs_leissa': (np.abs(elastic_hi[:9] - leissa_sq) / leissa_sq).round(5).tolist(),
        'ritz_convergence_P32_vs_P44_max_rel_first50': float(rel[:50].max()),
    }
    for a, b in zip(elastic_hi[:9], leissa_sq):
        print(f'  {a:9.3f}  Leissa {b:8.3f}  {100 * (a - b) / b:+.3f} %')

    sq = coef[:n_sq].astype(np.float32)  # [K, P, P]
    sq_lam = lam_hi[:n_sq].astype(np.float32)
    sq_lam[:3] = 0  # rigid modes (Ritz gives ~1e-3 for the last one from round-off)

    # circle
    circ = circle_modes()
    n_c = len(circ)
    leissa_c = {(2, 0): 5.253, (0, 1): 9.084, (3, 0): 12.23, (1, 1): 20.52, (4, 0): 21.6, (5, 0): 33.1, (2, 1): 35.2, (0, 2): 38.5}
    # Leissa Table 2.? lists these for nu = 0.33; recompute ours at nu = 0.33 for the comparison
    circ33 = circle_modes(n_max=6, k_max=9, nu=0.33)
    cmp = []
    for n, lam, R in circ33:
        if lam == 0:
            continue
        cmp.append((n, lam, R))
    # match each Leissa (n, s) by order of lambda within each n
    by_n = {}
    for n, lam, R in cmp:
        by_n.setdefault(n, []).append(lam)
    rows = []
    for (n, s), ref in leissa_c.items():
        ours = by_n.get(n, [])
        j = s - 1 if n < 2 else s  # n = 0, 1: the first elastic mode already has one nodal circle (rigid modes excluded)
        if 0 <= j < len(ours):
            rows.append({'n': n, 's': s, 'ours': round(ours[j], 3), 'leissa_recalled': ref, 'rel_err': round(abs(ours[j] - ref) / ref, 4)})
    report['circle'] = {'modes': n_c, 'lambda_max': float(max(m[1] for m in circ)), 'nu033_vs_leissa': rows}
    for row in rows:
        print('  circle', row)

    nr = circ[0][2].size
    c_n = np.array([m[0] for m in circ], np.float32)
    c_lam = np.array([m[1] for m in circ], np.float32)
    c_R = np.stack([m[2] for m in circ]).astype(np.float32)

    sq.tofile(os.path.join(OUT, 'square.bin'))
    c_R.tofile(os.path.join(OUT, 'circle.bin'))
    meta = {
        'nu': NU,
        'square': {'P': P_hi, 'K': n_sq, 'lambda': sq_lam.round(4).tolist(), 'domain': '[-1,1]^2, lambda uses side a',
                   'layout': 'float32 [K][P][P], phi_k(x,y) = sum_ij c[k][i][j] P_i(x) P_j(y), M-orthonormal on [-1,1]^2'},
        'circle': {'K': n_c, 'NR': nr, 'n': c_n.astype(int).tolist(), 'lambda': c_lam.round(4).tolist(),
                   'layout': 'float32 [K][NR] radial profile on r in [0,1]; phi = R(r) cos(n (theta - theta0)), mass-normalised on the unit disk'},
    }
    with open(os.path.join(OUT, 'plates.json'), 'w') as f:
        json.dump(meta, f)
    with open(os.path.join(ROOT, 'tools', 'plate_validation.json'), 'w') as f:
        json.dump(report, f, indent=1)
    print(f'wrote {n_sq} square modes ({sq.nbytes / 1e6:.1f} MB), {n_c} circle modes ({c_R.nbytes / 1e6:.2f} MB)')


if __name__ == '__main__':
    sys.exit(main())
