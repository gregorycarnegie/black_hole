"""Certificates for the Kerr vacuum Ricci components in BlackHole/KerrVacuum*.lean.

Mirrors the jets in KerrVacuumJet.lean and the contraction in Curvature.lean
(with inverseD already rewritten to `di`), forms ricci b c over S^k and divides
its numerator by N-1 = l0^2+l1^2+l2^2-1. Lean checks the printed quotient with
`ring`, so sympy is not in the trust base.

    uv run --no-project --with-requirements requirements-scripts.txt python curvature_certificates.py 0 0
"""

import io
import sys

import sympy as sp
from sympy import QQ
from sympy.polys.rings import ring

R, S, Si, r, c, m, l0, l1, l2, v0, v1, v2 = ring(
    "S Si r c m l0 l1 l2 v0 v1 v2", QQ)
l = [l0, l1, l2]
v = [v0, v1, v2]
F3, F4 = range(3), range(4)


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def basis(e):
    return [R(1) if i == e else R(0) for i in F3]


twist = cross(l, v)
radiusD = [l[i] + twist[i] for i in F3]
cosineD = cross(l, twist)


def ellD(e, i):
    return (r * (basis(e)[i] - l[i] * l[e]) - c * cross(l, basis(e))[i]) * Si


ellD_ = [[ellD(e, i) for i in F3] for e in F3]


def ellDD(f, e, i):
    return (radiusD[f] * (basis(e)[i] - l[i] * l[e])
            - r * (ellD_[f][i] * l[e] + l[i] * ellD_[f][e])
            - cosineD[f] * cross(l, basis(e))[i]
            - c * cross(ellD_[f], basis(e))[i]
            - ellD_[e][i] * (2 * r * radiusD[f] + 2 * c * cosineD[f])) * Si


def rDD(e, f):
    return (r * (basis(e)[f] - radiusD[e] * radiusD[f] + cosineD[e] * cosineD[f])
            - c * (radiusD[e] * cosineD[f] + cosineD[e] * radiusD[f])) * Si


def cDD(e, f):
    return (-r * (radiusD[e] * cosineD[f] + cosineD[e] * radiusD[f])
            - c * (basis(e)[f] - radiusD[e] * radiusD[f] + cosineD[e] * cosineD[f])) * Si


H = m * r * Si
HD = [m * (c**2 - r**2) * Si**2 * radiusD[e] - 2 * m * r * c * Si**2 * cosineD[e] for e in F3]


def HDD(e, f):
    a = 2 * m * r * (r**2 - 3 * c**2) * Si**3
    b = 2 * m * c * (3 * r**2 - c**2) * Si**3
    return (a * radiusD[e] * radiusD[f]
            + b * (radiusD[e] * cosineD[f] + cosineD[e] * radiusD[f])
            - a * cosineD[e] * cosineD[f]
            + m * (c**2 - r**2) * Si**2 * rDD(e, f) - 2 * m * r * c * Si**2 * cDD(e, f))


zero = R(0)
ell4 = [R(1)] + l
raised = [R(-1)] + l
sig = [-1, 1, 1, 1]
dell4 = [[zero] * 4] + [[zero] + ellD_[e] for e in F3]
ddell4 = [[[zero] * 4 for _ in F4] for _ in F4]
for i in F3:
    for j in F3:
        ddell4[i + 1][j + 1] = [zero] + [ellDD(i, j, k) for k in F3]
h4 = [zero] + HD
hh4 = [[zero] * 4 for _ in F4]
for i in F3:
    for j in F3:
        hh4[i + 1][j + 1] = HDD(i, j)
eta = [[R(sig[i]) if i == j else zero for j in F4] for i in F4]
inv = [[eta[i][j] - 2 * H * raised[i] * raised[j] for j in F4] for i in F4]
dg = [[[2 * h4[e] * ell4[i] * ell4[j]
        + 2 * H * (dell4[e][i] * ell4[j] + ell4[i] * dell4[e][j])
        for j in F4] for i in F4] for e in F4]


def ddg(e, f, i, j):
    return (2 * hh4[e][f] * ell4[i] * ell4[j]
            + 2 * h4[e] * (dell4[f][i] * ell4[j] + ell4[i] * dell4[f][j])
            + 2 * h4[f] * (dell4[e][i] * ell4[j] + ell4[i] * dell4[e][j])
            + 2 * H * (ddell4[e][f][i] * ell4[j] + dell4[f][i] * dell4[e][j]
                       + dell4[e][i] * dell4[f][j] + ell4[i] * ddell4[e][f][j]))


def di(e, a, b):
    # -rankDerivative (2H) (2 h4 e) raised (signature * dell4 e)
    dl = [sig[i] * dell4[e][i] for i in F4]
    return -(2 * h4[e] * raised[a] * raised[b]
             + 2 * H * (dl[a] * raised[b] + raised[a] * dl[b]))


def christoffel(a, b, c_):
    return sum((inv[a][d] * (dg[b][d][c_] + dg[c_][d][b] - dg[d][b][c_]) for d in F4), zero) / 2


def christoffelD(e, a, b, c_):
    return sum((di(e, a, d) * (dg[b][d][c_] + dg[c_][d][b] - dg[d][b][c_])
                + inv[a][d] * (ddg(e, b, d, c_) + ddg(e, c_, d, b) - ddg(e, d, b, c_))
                for d in F4), zero) / 2


def ricci(b, c_):
    G = {(a, x, y): christoffel(a, x, y) for a in F4 for x in F4 for y in F4}
    return sum((christoffelD(a, a, b, c_) - christoffelD(c_, a, b, a)
                + sum((G[a, a, d] * G[d, b, c_] - G[a, c_, d] * G[d, b, a] for d in F4), zero)
                for a in F4), zero)


def numerator(p):
    """p with Si = 1/S, as (k, P) where p = P/S^k and P has no Si."""
    k = p.degree(Si)
    return k, R({(mon[0] + k - mon[1], 0) + mon[2:]: coeff for mon, coeff in p.terms()})


def invariants(q):
    """q, a rotation-invariant scalar, as a polynomial in N = l.l, W = l.v, V = v.v."""
    gens = sp.symbols("l0 l1 l2 v0 v1 v2 N W V")
    L0, L1, L2, V0, V1, V2, N, W, V = gens
    G = sp.groebner([N - (L0**2 + L1**2 + L2**2), W - (L0 * V0 + L1 * V1 + L2 * V2),
                     V - (V0**2 + V1**2 + V2**2)], *gens, order="lex")
    _, rem = sp.reduced(q.as_expr(), G.exprs, *gens, order="lex")
    assert rem.free_symbols <= {N, W, V, *sp.symbols("S r c m")}, rem.free_symbols
    return sp.factor(rem)


def lean(expr):
    return str(expr).replace("**", "^")


if __name__ == "__main__":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")  # Lean source uses ℝ
    b, c_ = (int(x) for x in sys.argv[1:3])
    k, P = numerator(ricci(b, c_))
    Q, rem = P.div(l0**2 + l1**2 + l2**2 - 1)
    assert rem == 0, "needs S = r^2+c^2 as well; not handled here"
    print(f"-- ricci {b} {c_} = (N-1)*Q/S^{k}")
    print("  let N : ℝ := l 0^2+l 1^2+l 2^2;")
    print("  let W : ℝ := l 0*v 0+l 1*v 1+l 2*v 2;")
    print("  let V : ℝ := v 0^2+v 1^2+v 2^2;")
    print("  " + lean(invariants(Q)))
