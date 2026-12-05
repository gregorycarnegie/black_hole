"""Certificates for the Kerr vacuum Ricci components in BlackHole/KerrVacuum*.lean.

Mirrors the jets in KerrVacuumJet.lean and the contraction in Curvature.lean
(with inverseD already rewritten to `di`), forms ricci b c over S^k and divides
its numerator by N-1 = l0^2+l1^2+l2^2-1. Lean checks the printed quotient with
`ring`, so sympy is not in the trust base.

    uv run --no-project --with-requirements requirements-scripts.txt python curvature_certificates.py 0 0

`christoffel` writes BlackHole/KerrVacuumChristoffel.lean, every Christoffel symbol
in closed form reduced with N = 1, and `spatial b c` writes
BlackHole/KerrVacuumSpatial<b><c>.lean, which assembles ricci b c from those forms
and the derivative forms it needs. The forms are polynomials in 1/S, so `ring`
checks each one with no field_simp, and the assembly is one `linear_combination`.
"""

import io
import re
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


NU = l0**2 + l1**2 + l2**2 - 1
NAMES = ["S", "S⁻¹", "r", "c", "m", "l 0", "l 1", "l 2", "v 0", "v 1", "v 2"]


def lean_poly(p):
    """p, free of S and Si, in Lean syntax. Exponents carry `:ℕ`: bare `^2`
    makes a large real term take minutes to elaborate."""
    out = []
    for mon, co in sorted(p.terms(), reverse=True):
        fac = [nm if e == 1 else f"{nm}^({e}:ℕ)" for e, nm in zip(mon, NAMES) if e]
        num, den = co.numerator, co.denominator
        cs = str(abs(num)) if den == 1 else f"({abs(num)}/{den})"
        out.append(("-" if num < 0 else "+") + "*".join(([cs] if cs != "1" or not fac else []) + fac))
    return "".join(out).removeprefix("+") or "0"


def lean_si(p):
    """p, a polynomial in Si with no S, as a sum of (P_j)/S^j."""
    groups = {}
    for mon, co in p.terms():
        assert mon[0] == 0, "positive power of S"
        groups.setdefault(mon[1], {})[(0, 0) + mon[2:]] = co
    parts = [f"({lean_poly(R(groups[j]))})" + (f"/S^{j}" if j else "") for j in sorted(groups)]
    return "+".join(parts) or "0"


def wrap(text, indent="      ", width=96):
    lines, cur = [], ""
    for tok in re.split(r"(?=[+-])", text):
        if cur and len(cur) + len(tok) > width:
            lines.append(cur)
            cur = ""
        cur += tok
    return ("\n" + indent).join(lines + [cur])


EXPAND_G = """    simp only [Curvature.christoffel, Fin.sum_univ_succ]
    simp only [inv, dg, Matrix.of_apply]
    simp [KerrField.signature, Cartesian.eta, h4, dell4, ell4, raised]
    simp [H, HD, ellD, radiusD, cosineD, twist, cross_apply, Cartesian.basis]"""
EXPAND_GD = """    simp only [Curvature.christoffelD, inverseD_closed S r c m l v hunit]
    simp only [Fin.sum_univ_succ]
    simp only [di, KerrField.rankDerivative, inv, dg, ddg, Matrix.of_apply,
      Matrix.vecMulVec_apply, Matrix.neg_apply, Matrix.smul_apply, Matrix.add_apply, smul_eq_mul]
    simp [KerrField.signature, Cartesian.eta, hh4, h4, dell4, ddell4, ell4, raised]
    simp [H, HD, HDD, ellD, ellDD, radiusD, cosineD, twist, rDD, cDD,
      cross_apply, Cartesian.basis, dotProduct, Fin.sum_univ_succ]"""
ARGS = "(S r c m : ℝ) (l v : Cartesian.Space)\n    (hunit : l 0^2+l 1^2+l 2^2 = 1)"
HEAD = """module
{imports}

@[expose] public section
noncomputable section
namespace BlackHole.KerrVacuumJet
set_option linter.unusedSimpArgs false

/- Generated by curvature_certificates.py {cmd}. {doc} -/

"""


def closed_form(name, lhs, p, expand):
    """A theorem lhs = p mod N-1, checked by ring against p + (N-1)*q."""
    q, rem = p.div(NU)
    return f"""set_option maxHeartbeats 4000000 in
set_option maxRecDepth 100000 in
theorem {name} {ARGS} :
    {lhs} =
      {wrap(lean_si(rem))} := by
  have h : {lhs} =
      {wrap(lean_si(rem))}+(l 0^2+l 1^2+l 2^2-1)*
      ({wrap(lean_si(q))}) := by
{expand}
    ring
  rw [h, hunit, sub_self, zero_mul, add_zero]
"""


def christoffel_module():
    body = "\n".join(
        closed_form(f"gam_{a}_{b}_{c_}",
                    f"Curvature.christoffel (inv S r m l) (dg S r c m l v) {a} {b} {c_}",
                    christoffel(a, b, c_), EXPAND_G)
        for a in F4 for b in F4 for c_ in F4)
    return HEAD.format(imports="public import BlackHole.KerrVacuumJet", cmd="christoffel",
                       doc="Christoffel symbols of the Kerr jets\n   in closed form, reduced with |l|^2 = 1.") \
        + body + """
theorem christoffelD_time (S r c m : ℝ) (l v : Cartesian.Space)
    (hunit : l 0^2+l 1^2+l 2^2 = 1) (a b c' : Fin 4) :
    Curvature.christoffelD (inv S r m l) (dg S r c m l v) (ddg S r c m l v) 0 a b c' = 0 := by
  simp [Curvature.christoffelD, inverseD_closed S r c m l v hunit, di, KerrField.rankDerivative,
    Matrix.vecMulVec_apply, ddg, hh4, h4, dell4, ddell4]

end BlackHole.KerrVacuumJet
"""


def spatial_module(b, c_):
    """ricci b c (spatial, b, c ≥ 1) from the closed forms, as one linear_combination."""
    G = {(a, x, y): christoffel(a, x, y).rem(NU) for a in F4 for x in F4 for y in F4}
    derivs, total = {}, R(0)

    def gd(e, a, x, y):
        if e == 0:
            return R(0)  # christoffelD_time
        derivs.setdefault((e, a, x, y), christoffelD(e, a, x, y))
        return derivs[e, a, x, y].rem(NU)

    for a in F4:
        total += gd(a, a, b, c_) - gd(c_, a, b, a)
        for d in F4:
            total += G[a, a, d] * G[d, b, c_] - G[a, c_, d] * G[d, b, a]
    (A, B), rem = total.div([NU, Si * (r**2 + c**2) - 1])
    assert rem == 0
    lemmas = "\n".join(
        closed_form("gamD_{}_{}_{}_{}".format(*k), "Curvature.christoffelD (inv S r m l) "
                    "(dg S r c m l v) (ddg S r c m l v) {} {} {} {}".format(*k), p, EXPAND_GD)
        for k, p in sorted(derivs.items()))
    names = [f"gam_{a}_{x}_{y}" for a in F4 for x in F4 for y in F4] + \
        ["gamD_{}_{}_{}_{}".format(*k) for k in sorted(derivs)]
    rewrites = ",\n      ".join(f"{n} S r c m l v hunit" for n in names)
    return HEAD.format(imports="public import BlackHole.KerrVacuumChristoffel", cmd=f"spatial {b} {c_}",
                       doc=f"ricci {b} {c_} from the closed-form\n   Christoffel symbols.") + lemmas + f"""
set_option maxHeartbeats 8000000 in
set_option maxRecDepth 100000 in
theorem ricci_space_{b}{c_}_zero (S r c m : ℝ) (l v : Cartesian.Space)
    (hunit : l 0^2+l 1^2+l 2^2 = 1) (hS : S ≠ 0)
    (hsigma : S = r^2+c^2) :
    Curvature.ricci (inv S r m l) (dg S r c m l v) (ddg S r c m l v) {b} {c_} = 0 := by
  have hinv : S⁻¹*(r^2+c^2) = 1 := by rw [← hsigma]; exact inv_mul_cancel₀ hS
  simp only [Curvature.ricci, Fin.sum_univ_four, christoffelD_time S r c m l v hunit]
  simp only [{rewrites}]
  linear_combination
    ({wrap(lean_si(A))})*hunit+
    ({wrap(lean_si(B))})*hinv

end BlackHole.KerrVacuumJet
"""


if __name__ == "__main__":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")  # Lean source uses ℝ
    if sys.argv[1] == "christoffel":
        with open("BlackHole/KerrVacuumChristoffel.lean", "w", encoding="utf-8", newline="\n") as f:
            f.write(christoffel_module())
        sys.exit()
    if sys.argv[1] == "spatial":
        b, c_ = (int(x) for x in sys.argv[2:4])
        with open(f"BlackHole/KerrVacuumSpatial{b}{c_}.lean", "w", encoding="utf-8", newline="\n") as f:
            f.write(spatial_module(b, c_))
        sys.exit()
    b, c_ = (int(x) for x in sys.argv[1:3])
    k, P = numerator(ricci(b, c_))
    Q, rem = P.div(l0**2 + l1**2 + l2**2 - 1)
    assert rem == 0, "needs S = r^2+c^2 as well; not handled here"
    print(f"-- ricci {b} {c_} = (N-1)*Q/S^{k}")
    print("  let N : ℝ := l 0^2+l 1^2+l 2^2;")
    print("  let W : ℝ := l 0*v 0+l 1*v 1+l 2*v 2;")
    print("  let V : ℝ := v 0^2+v 1^2+v 2^2;")
    print("  " + lean(invariants(Q)))
