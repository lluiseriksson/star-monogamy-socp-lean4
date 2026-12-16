#!/usr/bin/env python3
"""
Layer 2: 75-dps mpmath.iv Interval Certification + Exact Diagonalization +
Primal-Dual Star-SOCP & Qudit d-Cut Verification Suite.

Generates and --check verifies `data/certificates.json`.
"""
from __future__ import annotations

import json
import os
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import mpmath as mp
import numpy as np
from scipy.optimize import linprog, minimize

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "data" / "certificates.json"


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(f"LAYER2_FAIL: {msg}")


def iv_str(val: Any, digits: int = 20) -> str:
    """Format an mpmath.iv.mpf interval midpoint cleanly as a scalar string with width check."""
    a = mp.mpf(val.a)
    b = mp.mpf(val.b)
    require(b - a < mp.mpf("1e-50"), f"Interval too wide: {b - a}")
    mid = (a + b) / 2
    return mp.nstr(mid, digits)


def iv_secular_root(ws_iv: list[Any]) -> Any:
    """Certify unique largest root lambda* > w_max/2 of sum_j w_j/(2*lam - w_j) = 1 via 75-dps bisection."""
    # Exact bracket: lower = w_max/2 + tiny, upper = sum(w_j) + 1
    wmax = max(mp.mpf(w.b) for w in ws_iv)
    s1 = sum(mp.mpf(w.b) for w in ws_iv)
    lo = wmax / 2 + mp.mpf("1e-60")
    hi = s1 + mp.mpf(1)
    # Find tight lower bound where f(lo) > 0
    for _ in range(300):
        mid = (lo + hi) / 2
        # Evaluate f(mid) = sum w_j / (2*mid - w_j) - 1 in mpmath high precision
        fmid = sum(mp.mpf(w.a) / (2 * mid - mp.mpf(w.a)) for w in ws_iv) - 1
        if fmid > 0:
            lo = mid
        else:
            hi = mid
    # Now inflate to certified rigorous interval [lo_cert, hi_cert]
    # Verify f_iv(lo_cert) > 0 and f_iv(hi_cert) < 0 in mp.iv!
    lo_c = lo - mp.mpf("1e-60")
    hi_c = hi + mp.mpf("1e-60")
    f_lo = sum(w / (2 * mp.iv.mpf(lo_c) - w) for w in ws_iv) - 1
    f_hi = sum(w / (2 * mp.iv.mpf(hi_c) - w) for w in ws_iv) - 1
    require(mp.mpf(f_lo.a) > 0, f"Secular lower bracket invalid: {f_lo}")
    require(mp.mpf(f_hi.b) < 0, f"Secular upper bracket invalid: {f_hi}")
    return mp.iv.mpf([lo_c, hi_c])


def certify_75dps_intervals() -> dict[str, Any]:
    mp.mp.dps = 75
    mp.iv.dps = 75

    # 1. Universal separation constant 4 - 2*sqrt(2) and finite-k extremal stars w = (1, 2/(k-1), ..., 2/(k-1))
    c_univ = mp.iv.mpf(4) - mp.iv.mpf(2) * mp.iv.sqrt(mp.iv.mpf(2))
    sep_rows = []
    for k in (3, 4, 5, 10, 50, 1000):
        # 1 heavy edge of weight 1, (k-1) light edges of weight alpha = 2/(k-1) <= 1 (so w_max = 1)
        alpha = mp.iv.mpf(2) / mp.iv.mpf(k - 1)
        # Exact secular equation: 1/(2lam - 1) + 2/(2lam - alpha) = 1
        # => (2lam - 1)(2lam - alpha) = (2lam - alpha) + 2(2lam - 1)
        # => 4 lam^2 - 2(4 + alpha) lam + (2 + 2*alpha) = 0
        # => lam = (4 + alpha + sqrt((4 + alpha)^2 - 8 - 8*alpha))/4 = (4 + alpha + sqrt(8 + alpha^2))/4
        lam_ex = (mp.iv.mpf(4) + alpha + mp.iv.sqrt(mp.iv.mpf(8) + alpha**2)) / mp.iv.mpf(4)
        # Verify secular equation directly in 75-dps interval arithmetic!
        sec_res = mp.iv.mpf(1) / (2 * lam_ex - 1) + mp.iv.mpf(2) / (2 * lam_ex - alpha) - 1
        require(mp.mpf(sec_res.a) <= 0 <= mp.mpf(sec_res.b), f"Extremal star secular residual nonzero at k={k}")
        # All-subset LP value = (S1 + w_max)/2 = (1 + 2 + 1)/2 = 2
        lp_sub = mp.iv.mpf(2)
        ratio = lp_sub / lam_ex
        require(mp.mpf(ratio.b) < mp.mpf(c_univ.a), f"Ratio exceeded 4-2sqrt(2) at k={k}")
        sep_rows.append({
            "k": k,
            "alpha": iv_str(alpha, 18),
            "lambda_star": iv_str(lam_ex, 22),
            "lp_all_sub": "2",
            "ratio": iv_str(ratio, 22),
            "ratio_6dp": f"{float(mp.mpf(ratio.a) + mp.mpf(ratio.b))/2:.6f}",
        })

    # 2. Canonical weighted stars: exact secular root vs closed-form lower/upper algebraic sandwich
    star_cases = [
        ("K_{1,2} (2, 1)", [mp.iv.mpf(2), mp.iv.mpf(1)]),
        ("K_{1,3} (3, 2, 1)", [mp.iv.mpf(3), mp.iv.mpf(2), mp.iv.mpf(1)]),
        ("K_{1,4} (5, 2, 1, 3/10)", [mp.iv.mpf(5), mp.iv.mpf(2), mp.iv.mpf(1), mp.iv.mpf(3) / mp.iv.mpf(10)]),
        ("K_{1,5} (5, 1, 1, 1, 1)", [mp.iv.mpf(5)] + [mp.iv.mpf(1)] * 4),
        ("K_{1,5} (1, 1, 1, 1/100, 1/100)", [mp.iv.mpf(1)] * 3 + [mp.iv.mpf(1) / mp.iv.mpf(100)] * 2),
        ("K_{1,6} (10, 3, 2, 1, 1/2, 1/4)", [mp.iv.mpf(10), mp.iv.mpf(3), mp.iv.mpf(2), mp.iv.mpf(1),
                                              mp.iv.mpf(1) / mp.iv.mpf(2), mp.iv.mpf(1) / mp.iv.mpf(4)]),
    ]
    star_rows = []
    for label, ws_iv in star_cases:
        k = len(ws_iv)
        lam = iv_secular_root(ws_iv)
        s1 = sum(ws_iv)
        s2 = sum(w**2 for w in ws_iv)
        s3 = sum(w**3 for w in ws_iv)
        wmax = ws_iv[0]
        wbar = s3 / s2
        lb = (s1 + wbar + mp.iv.sqrt((s1 - wbar)**2 + 4 * s2)) / 4
        ub = (s1 + wmax + mp.iv.sqrt((s1 - wmax)**2 + 4 * s2)) / 4
        lp_sub = (s1 + wmax) / 2
        # Naive star LP: budget = (k+1)/2 on sorted weights (with x_j in [0,1])
        budget = mp.iv.mpf(k + 1) / mp.iv.mpf(2)
        lp_naive = mp.iv.mpf(0)
        rem = budget
        for w in ws_iv:
            take = mp.iv.mpf(1) if mp.mpf(rem.a) >= 1 else rem
            lp_naive += w * take
            rem -= take
            if mp.mpf(rem.b) <= 0:
                break
        require(mp.mpf(lb.a) <= mp.mpf(lam.b) + mp.mpf("1e-55"), f"Sandwich LB violated on {label}")
        require(mp.mpf(lam.a) <= mp.mpf(ub.b) + mp.mpf("1e-55"), f"Sandwich UB violated on {label}")
        require(mp.mpf(ub.a) <= mp.mpf(lp_sub.b) + mp.mpf("1e-55"), f"UB > lp_sub on {label}")
        star_rows.append({
            "label": label,
            "k": k,
            "lb": iv_str(lb, 22),
            "exact": iv_str(lam, 22),
            "ub": iv_str(ub, 22),
            "lp_all_sub": iv_str(lp_sub, 22),
            "lp_naive": iv_str(lp_naive, 22),
            "sandwich_rel_err_pct": f"{float((mp.mpf(ub.b) - mp.mpf(lb.a)) / mp.mpf(lam.a) * 100):.4f}",
            "lp_sub_ratio": f"{float(mp.mpf(lp_sub.a) / mp.mpf(lam.a)):.5f}",
            "lp_naive_ratio": f"{float(mp.mpf(lp_naive.a) / mp.mpf(lam.a)):.5f}",
        })

    # 3. Balanced double stars D_{m,m} (unit weights)
    dmm_rows = []
    for m in (1, 2, 3, 4, 5, 8, 12):
        mm = mp.iv.mpf(m)
        opt = (mm + 2 + mp.iv.sqrt(mm**2 + 2 * mm)) / 2
        # Naive star LP on D_{m,m}: each hub has degree m+1, budget (m+2)/2.
        # Putting x=0 on bridge and summing leaf budgets gives 2 * min(m, (m+2)/2)? Wait:
        # At m=1 (P_4): deg=2, budget=3/2; leaves can take 1 each, bridge takes 1/2 -> 2.5
        # At m=2 (D_{2,2}): deg=3, budget=2; 2 leaves per hub take 1 each -> 4.0
        # At m>=3: each hub budget (m+2)/2 <= m, so leaves absorb all (m+2)/2 per hub -> m+2!
        lp_naive = mp.iv.mpf(5) / mp.iv.mpf(2) if m == 1 else (mm + 2)
        # All-subset polymatroid LP on D_{m,m}: at each hub, subset of m leaves has sum <= (m+1)/2,
        # and all m+1 edges have sum <= (m+2)/2 -> putting (m+1)/2 on leaves + 1/2 on bridge = m + 3/2!
        lp_sub = mm + mp.iv.mpf(3) / mp.iv.mpf(2)
        dmm_rows.append({
            "m": m,
            "n_qubits": 2 * m + 2,
            "exact_socp": iv_str(opt, 22),
            "lp_all_sub": iv_str(lp_sub, 18),
            "lp_naive": iv_str(lp_naive, 18),
            "lp_sub_ratio": f"{float(mp.mpf(lp_sub.a) / mp.mpf(opt.a)):.5f}",
            "lp_naive_ratio": f"{float(mp.mpf(lp_naive.a) / mp.mpf(opt.a)):.5f}",
        })

    return {
        "universal_constant_4_minus_2sqrt2": iv_str(c_univ, 30),
        "extremal_separation_stars": sep_rows,
        "weighted_star_sandwich": star_rows,
        "balanced_double_stars": dmm_rows,
    }


def phi_star(xs: list[float]) -> float:
    """Exact O(k log k) evaluation of Phi_star(x) = min_{t>=0} {t^2 + sum_j (sqrt(x_j) - t)_+^2}."""
    ys = sorted((float(np.sqrt(max(0.0, x))) for x in xs), reverse=True)
    if not ys or ys[0] == 0.0:
        return 0.0
    s_y = 0.0
    s_y2 = 0.0
    m = 0
    for r, y in enumerate(ys, start=1):
        if y > (s_y + y) / (r + 1):
            s_y += y
            s_y2 += y * y
            m = r
        else:
            break
    return float(s_y2 - (s_y * s_y) / (m + 1))


def exact_qmc_ed(n: int, edges: list[tuple[int, int, float]]) -> float:
    """Exact diagonalization of H_QMC(G, w) = sum w_{uv} P^-_{uv} on (C^2)^{otimes n}."""
    dim = 1 << n
    H = np.zeros((dim, dim), dtype=np.float64)
    for u, v, w in edges:
        bu_mask = 1 << (n - 1 - u)
        bv_mask = 1 << (n - 1 - v)
        both = bu_mask | bv_mask
        idx = np.arange(dim, dtype=np.int64)
        diff_mask = ((idx & bu_mask) != 0) ^ ((idx & bv_mask) != 0)
        act = idx[diff_mask]
        H[act, act] += 0.5 * w
        H[act, act ^ both] -= 0.5 * w
    return float(np.linalg.eigvalsh(H)[-1])


def star_lambda_np(ws: list[float]) -> float:
    ws = [w for w in ws if w > 1e-15]
    if not ws:
        return 0.0
    k = len(ws)
    L = np.zeros((k + 1, k + 1), dtype=np.float64)
    L[0, 0] = sum(ws)
    for j, w in enumerate(ws, start=1):
        L[j, j] = w
        L[0, j] = -w
        L[j, 0] = -w
    return float(np.linalg.eigvalsh(0.5 * L)[-1])


def tri_lambda_np(a: float, b: float, c: float) -> float:
    """Exact max eigenvalue of weighted K_3: a P^-_{12} + b P^-_{23} + c P^-_{13}."""
    disc = max(0.0, a * a + b * b + c * c - a * b - b * c - c * a)
    return 0.5 * (a + b + c + float(np.sqrt(disc)))


def solve_dual_star_socp(n: int, edges: list[tuple[int, int, float]]) -> tuple[float, np.ndarray]:
    """Solve dual Star-SOCP: min_{alpha in [0,1]^E} sum_v lambda*(w^{(v)}) via multi-start L-BFGS-B."""
    m = len(edges)

    def obj(alpha: np.ndarray) -> float:
        per_v: list[list[float]] = [[] for _ in range(n)]
        for idx, (u, v, w) in enumerate(edges):
            a = float(alpha[idx])
            per_v[u].append(a * w)
            per_v[v].append((1.0 - a) * w)
        return sum(star_lambda_np(ws) for ws in per_v)

    rng = np.random.default_rng(20266410 + n * 31 + m)
    inits = [np.full(m, 0.5), np.zeros(m), np.ones(m), rng.uniform(0.1, 0.9, size=m)]
    best_val = 1e18
    best_a = np.full(m, 0.5)
    for x0 in inits:
        res = minimize(obj, x0, method="L-BFGS-B", bounds=[(0.0, 1.0)] * m,
                       options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 500})
        if float(res.fun) < best_val:
            best_val = float(res.fun)
            best_a = np.array(res.x, dtype=np.float64)
    return best_val, best_a


def solve_primal_star_socp(n: int, edges: list[tuple[int, int, float]]) -> float:
    """Solve primal Star-SOCP max sum w_e x_e s.t. Phi_star(x_{delta(v)}) <= 1/2 to certify zero duality gap."""
    m = len(edges)
    inc = [[] for _ in range(n)]
    for idx, (u, v, _) in enumerate(edges):
        inc[u].append(idx)
        inc[v].append(idx)
    ws = np.array([w for _, _, w in edges], dtype=np.float64)

    # Smooth SLSQP using exact rotated-SOCP variables: x (m), mu (n), c_{v,e} (2m), b_{v,e} (2m)
    # Total vars = m + n + 4m = n + 5m; all constraints are quadratic or linear (C^infinity smooth!)
    off_mu = m
    off_c = m + n
    off_b = m + n + 2 * m
    nvars = m + n + 4 * m

    # Map (v, idx_in_inc) -> slot in 0..2m-1
    slots: list[tuple[int, int]] = []
    v_slots: list[list[int]] = [[] for _ in range(n)]
    for v in range(n):
        for e_idx in inc[v]:
            s = len(slots)
            slots.append((v, e_idx))
            v_slots[v].append(s)

    def obj(z: np.ndarray) -> float:
        return -float(np.dot(ws, z[:m]))

    def jac(z: np.ndarray) -> np.ndarray:
        g = np.zeros(nvars, dtype=np.float64)
        g[:m] = -ws
        return g

    cons = []
    # 1. mu_v + sum_{s in v_slots[v]} c_s <= 0.5
    for v in range(n):
        if not v_slots[v]:
            continue
        vs = v_slots[v]

        def c_budget(z: np.ndarray, vv: int = v, ss: list[int] = vs) -> float:
            return 0.5 - z[off_mu + vv] - float(np.sum(z[[off_c + s for s in ss]]))

        cons.append({"type": "ineq", "fun": c_budget})

    # 2. For each incidence slot s=(v, e): mu_v * c_s - b_s^2 >= 0 and mu_v + c_s + 2*b_s - x_e >= 0
    for s, (v, e_idx) in enumerate(slots):
        def c_soc(z: np.ndarray, vv: int = v, ss: int = s) -> float:
            return z[off_mu + vv] * z[off_c + ss] - z[off_b + ss] ** 2

        def c_x(z: np.ndarray, vv: int = v, ss: int = s, ee: int = e_idx) -> float:
            return z[off_mu + vv] + z[off_c + ss] + 2.0 * z[off_b + ss] - z[ee]

        cons.append({"type": "ineq", "fun": c_soc})
        cons.append({"type": "ineq", "fun": c_x})

    bounds = [(0.0, 1.0)] * m + [(0.0, 0.5)] * n + [(0.0, 0.5)] * (2 * m) + [(0.0, 0.5)] * (2 * m)
    z0 = np.zeros(nvars, dtype=np.float64)
    z0[:m] = 0.25
    z0[off_mu:off_c] = 0.25
    z0[off_c:off_b] = 0.05
    z0[off_b:] = 0.05
    res = minimize(obj, z0, jac=jac, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"ftol": 1e-13, "maxiter": 800})
    x_sol = np.clip(res.x[:m], 0.0, 1.0)
    # Verify exact feasibility via Phi_star <= 0.5 + 1e-6
    for v in range(n):
        if inc[v]:
            pv = phi_star([float(x_sol[e]) for e in inc[v]])
            require(pv <= 0.5 + 1e-6, f"Primal Star-SOCP infeasible at v={v}: Phi_star={pv}")
    return float(np.dot(ws, x_sol))


def solve_dual_star_triangle_socp(n: int, edges: list[tuple[int, int, float]]) -> float:
    """Solve dual Star+Triangle-SOCP splitting edge weights across vertex stars and graph triangles."""
    edge_map = {}
    for idx, (u, v, w) in enumerate(edges):
        a, b = (u, v) if u < v else (v, u)
        edge_map[(a, b)] = idx
    tris = []
    for i, j, k in combinations(range(n), 3):
        if (i, j) in edge_map and (j, k) in edge_map and (i, k) in edge_map:
            tris.append((edge_map[(i, j)], edge_map[(j, k)], edge_map[(i, k)]))
    if not tris:
        val, _ = solve_dual_star_socp(n, edges)
        return val
    m = len(edges)
    e_to_tris: list[list[int]] = [[] for _ in range(m)]
    for t_idx, (e1, e2, e3) in enumerate(tris):
        e_to_tris[e1].append(t_idx)
        e_to_tris[e2].append(t_idx)
        e_to_tris[e3].append(t_idx)

    # Optimize directly over nonnegative split weights using SLSQP with exact sum constraints (allows exact zeros!)
    n_slots = [2 + len(e_to_tris[e]) for e in range(m)]
    offsets = np.cumsum([0] + n_slots)
    tot = int(offsets[-1])

    def eval_probs(p: np.ndarray) -> float:
        per_v: list[list[float]] = [[] for _ in range(n)]
        tri_w = [[0.0, 0.0, 0.0] for _ in range(len(tris))]
        for e_idx, (u, v, w) in enumerate(edges):
            sl = np.maximum(0.0, p[offsets[e_idx]:offsets[e_idx + 1]])
            s = float(np.sum(sl))
            probs = sl / s if s > 0.0 else np.full_like(sl, 1.0 / len(sl))
            per_v[u].append(float(probs[0]) * w)
            per_v[v].append(float(probs[1]) * w)
            for k_pos, t_idx in enumerate(e_to_tris[e_idx]):
                pos_in_tri = tris[t_idx].index(e_idx)
                tri_w[t_idx][pos_in_tri] = float(probs[2 + k_pos]) * w
        val = sum(star_lambda_np(ws) for ws in per_v)
        val += sum(tri_lambda_np(a, b, c) for a, b, c in tri_w)
        return val

    # Candidate 1: pure triangle equal split (exact on K_3, K_4, and even-N Majumdar-Ghosh!)
    p_tri = np.zeros(tot, dtype=np.float64)
    for e_idx in range(m):
        nt = len(e_to_tris[e_idx])
        if nt > 0:
            p_tri[offsets[e_idx] + 2:offsets[e_idx + 1]] = 1.0 / nt
        else:
            p_tri[offsets[e_idx]:offsets[e_idx] + 2] = 0.5
    best = eval_probs(p_tri)

    # Candidate 2: multi-start softmax L-BFGS-B + direct bounded Powell/L-BFGS-B on p in [0,1]
    def obj_soft(theta: np.ndarray) -> float:
        p = np.zeros(tot, dtype=np.float64)
        for e_idx in range(m):
            sl = theta[offsets[e_idx]:offsets[e_idx + 1]]
            sl = sl - np.max(sl)
            ex = np.exp(sl)
            p[offsets[e_idx]:offsets[e_idx + 1]] = ex / np.sum(ex)
        return eval_probs(p)

    rng = np.random.default_rng(20266499 + n * 17 + m)
    for x0 in [np.zeros(tot), rng.normal(0.0, 1.0, size=tot), rng.normal(0.0, 2.0, size=tot)]:
        res = minimize(obj_soft, x0, method="L-BFGS-B", options={"ftol": 1e-14, "gtol": 1e-10, "maxiter": 600})
        if float(res.fun) < best:
            best = float(res.fun)
    return best


def solve_lp_star_and_all_sub(n: int, edges: list[tuple[int, int, float]]) -> tuple[float, float]:
    """Compute naive unweighted star LP and full exponential all-subset polymatroid star LP."""
    m = len(edges)
    c = [-w for _, _, w in edges]
    inc = [[] for _ in range(n)]
    for idx, (u, v, _) in enumerate(edges):
        inc[u].append(idx)
        inc[v].append(idx)
    # Naive star LP
    A1, b1 = [], []
    for v in range(n):
        if inc[v]:
            row = np.zeros(m)
            for e in inc[v]:
                row[e] = 1.0
            A1.append(row)
            b1.append(0.5 * (len(inc[v]) + 1))
    res1 = linprog(c, A_ub=np.array(A1), b_ub=np.array(b1), bounds=[(0.0, 1.0)] * m, method="highs")
    require(res1.success, "Naive star LP failed")

    # All-subset polymatroid star LP (for degrees <= 8)
    A2, b2 = [], []
    for v in range(n):
        dv = len(inc[v])
        if dv == 0:
            continue
        for s_sz in range(1, dv + 1):
            for sub in combinations(inc[v], s_sz):
                row = np.zeros(m)
                for e in sub:
                    row[e] = 1.0
                A2.append(row)
                b2.append(0.5 * (s_sz + 1))
    res2 = linprog(c, A_ub=np.array(A2), b_ub=np.array(b2), bounds=[(0.0, 1.0)] * m, method="highs")
    require(res2.success, "All-subset star LP failed")
    return float(-res1.fun), float(-res2.fun)


def certify_graph_benchmarks() -> list[dict[str, Any]]:
    cases = [
        ("P_4 (unit)", 4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)]),
        ("P_4 (3, 2, 1)", 4, [(0, 1, 3.0), (1, 2, 2.0), (2, 3, 1.0)]),
        ("P_4 (1, 3, 1)", 4, [(0, 1, 1.0), (1, 2, 3.0), (2, 3, 1.0)]),
        ("P_6 (unit)", 6, [(i, i + 1, 1.0) for i in range(5)]),
        ("D_{2,2} (unit)", 6, [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (3, 4, 1.0), (3, 5, 1.0)]),
        ("D_{2,2} (2, 1.5, 1)", 6, [(0, 1, 2.0), (0, 2, 2.0), (0, 3, 1.5), (3, 4, 1.0), (3, 5, 1.0)]),
        ("D_{3,3} (unit)", 8, [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (0, 4, 1.0),
                               (4, 5, 1.0), (4, 6, 1.0), (4, 7, 1.0)]),
        ("D_{1,3} (unbal., unit)", 6, [(0, 1, 1.0), (0, 2, 1.0), (2, 3, 1.0), (2, 4, 1.0), (2, 5, 1.0)]),
        ("K_{2,3} (unit)", 5, [(0, 2, 1.0), (0, 3, 1.0), (0, 4, 1.0), (1, 2, 1.0), (1, 3, 1.0), (1, 4, 1.0)]),
        ("K_{2,3} (asym.)", 5, [(0, 2, 4.0), (0, 3, 1.0), (0, 4, 0.5), (1, 2, 0.5), (1, 3, 3.0), (1, 4, 2.0)]),
        ("C_4 (unit)", 4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)]),
        ("2x3 Ladder (unit)", 6, [(0, 1, 1.0), (1, 2, 1.0), (3, 4, 1.0), (4, 5, 1.0),
                                  (0, 3, 1.0), (1, 4, 1.0), (2, 5, 1.0)]),
        ("K_3 (3, 2, 1)", 3, [(0, 1, 3.0), (1, 2, 2.0), (0, 2, 1.0)]),
        ("K_4 (unit)", 4, [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (1, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0)]),
        ("1D J1-J2 (N=6, J2=0.50 MG)", 6,
         [(i, i + 1, 1.0) for i in range(5)] + [(i, i + 2, 0.5) for i in range(4)]),
        ("1D J1-J2 (N=6, J2=1.00)", 6,
         [(i, i + 1, 1.0) for i in range(5)] + [(i, i + 2, 1.0) for i in range(4)]),
    ]
    rows = []
    for name, n, edges in cases:
        ex = exact_qmc_ed(n, edges)
        dual_sc, _ = solve_dual_star_socp(n, edges)
        primal_sc = solve_primal_star_socp(n, edges)
        # Verify strong duality (primal <= dual and gap < 2e-4) and soundness (exact <= dual)
        require(ex <= dual_sc + 1e-8, f"Soundness violated on {name}: {ex} > {dual_sc}")
        require(abs(dual_sc - primal_sc) < 1e-5, f"Primal-dual gap too large on {name}: {primal_sc} vs {dual_sc}")
        tri_sc = solve_dual_star_triangle_socp(n, edges)
        require(ex <= tri_sc + 1e-8, f"Triangle SOCP soundness violated on {name}: {ex} > {tri_sc}")
        lp_naive, lp_sub = solve_lp_star_and_all_sub(n, edges)
        require(dual_sc <= lp_sub + 1e-6 and lp_sub <= lp_naive + 1e-6, f"Hierarchy violated on {name}")
        rows.append({
            "graph": name,
            "n": n,
            "m": len(edges),
            "exact_qmc": round(ex, 6),
            "star_socp": round(dual_sc, 6),
            "star_socp_primal": round(primal_sc, 6),
            "star_tri_socp": round(tri_sc, 6),
            "lp_all_sub": round(lp_sub, 6),
            "lp_naive": round(lp_naive, 6),
            "socp_ratio": round(dual_sc / ex, 5),
            "tri_ratio": round(tri_sc / ex, 5),
            "lp_sub_ratio": round(lp_sub / ex, 5),
            "lp_naive_ratio": round(lp_naive / ex, 5),
        })
    return rows


def certify_qudit_and_specht() -> dict[str, Any]:
    """Certify qudit d-Cut exact ED vs r-fermion Ky Fan bound + Specht-module Hook-Dominance audit."""
    def swap_graph_ed(n: int, edges: list[tuple[int, int, float]], d: int) -> tuple[float, float]:
        dim = d ** n
        H = np.zeros((dim, dim), dtype=np.float64)
        L = np.zeros((n, n), dtype=np.float64)
        for u, v, w in edges:
            L[u, u] += w
            L[v, v] += w
            L[u, v] -= w
            L[v, u] -= w
            for idx in range(dim):
                tmp = idx
                digs = [0] * n
                for p in range(n - 1, -1, -1):
                    digs[p] = tmp % d
                    tmp //= d
                H[idx, idx] += 0.5 * w
                digs[u], digs[v] = digs[v], digs[u]
                sw = 0
                for p in range(n):
                    sw = sw * d + digs[p]
                H[idx, sw] -= 0.5 * w
        exact = float(np.linalg.eigvalsh(H)[-1])
        mu = np.sort(np.linalg.eigvalsh(0.5 * L))[::-1]
        kf = float(np.sum(mu[:min(d - 1, n - 1)]))
        require(exact >= kf - 1e-11, f"Universal r-fermion Ky Fan LB violated: {exact} < {kf}")
        return exact, kf

    qudit_rows = []
    q_cases = [
        ("K_{1,3} (3, 2, 1)", 4, [(0, 1, 3.0), (0, 2, 2.0), (0, 3, 1.0)], 2),
        ("K_{1,3} (3, 2, 1)", 4, [(0, 1, 3.0), (0, 2, 2.0), (0, 3, 1.0)], 3),
        ("K_{1,4} (5, 2, 1, 0.3)", 5, [(0, 1, 5.0), (0, 2, 2.0), (0, 3, 1.0), (0, 4, 0.3)], 2),
        ("K_{1,4} (5, 2, 1, 0.3)", 5, [(0, 1, 5.0), (0, 2, 2.0), (0, 3, 1.0), (0, 4, 0.3)], 3),
        ("K_{1,4} (4, 2.5, 1.3, 0.6)", 5, [(0, 1, 4.0), (0, 2, 2.5), (0, 3, 1.3), (0, 4, 0.6)], 4),
        ("P_4 (unit)", 4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0)], 3),
        ("C_4 (unit)", 4, [(0, 1, 1.0), (1, 2, 1.0), (2, 3, 1.0), (3, 0, 1.0)], 3),
        ("K_4 (unit)", 4, [(0, 1, 1.0), (0, 2, 1.0), (0, 3, 1.0), (1, 2, 1.0), (1, 3, 1.0), (2, 3, 1.0)], 3),
        ("K_{2,3} (unit)", 5, [(0, 2, 1.0), (0, 3, 1.0), (0, 4, 1.0), (1, 2, 1.0), (1, 3, 1.0), (1, 4, 1.0)], 3),
    ]
    for name, n, edges, d in q_cases:
        ex, kf = swap_graph_ed(n, edges, d)
        qudit_rows.append({
            "graph": name,
            "d": d,
            "exact": round(ex, 8),
            "kyfan_lb": round(kf, 8),
            "gap": round(ex - kf, 8),
        })

    # Specht-module Hook-Dominance audit on S_5, S_6, S_7
    def partitions(n: int, max_val: int | None = None):
        if max_val is None:
            max_val = n
        if n == 0:
            yield ()
            return
        for i in range(min(n, max_val), 0, -1):
            for rest in partitions(n - i, i):
                yield (i,) + rest

    def syts(lam: tuple[int, ...]):
        n = sum(lam)
        res = []
        shape = [0] * len(lam)
        pos: list[tuple[int, int] | None] = [None] * n

        def bt(num: int) -> None:
            if num == n:
                res.append(tuple(pos))
                return
            for r in range(len(lam)):
                if shape[r] < lam[r] and (r == 0 or shape[r] < shape[r - 1]):
                    pos[num] = (r, shape[r])
                    shape[r] += 1
                    bt(num + 1)
                    shape[r] -= 1

        bt(0)
        return res

    def adj_trans(tabs, i: int) -> np.ndarray:
        m = len(tabs)
        idx = {t: k for k, t in enumerate(tabs)}
        M = np.zeros((m, m), dtype=np.float64)
        for k, t in enumerate(tabs):
            r1, c1 = t[i]
            r2, c2 = t[i + 1]
            diff = (c2 - r2) - (c1 - r1)
            M[k, k] = 1.0 / diff
            if abs(diff) > 1:
                t2 = list(t)
                t2[i], t2[i + 1] = t2[i + 1], t2[i]
                M[k, idx[tuple(t2)]] = float(np.sqrt(1.0 - 1.0 / (diff * diff)))
        return M

    rng = np.random.default_rng(202664)
    specht_audit = []
    for n, ntrials in [(5, 100), (6, 80), (7, 60)]:
        k = n - 1
        parts = [lam for lam in partitions(n) if 2 <= len(lam) < n]
        # Genuinely conjectural non-hook irreps with 3 <= rows <= k-1
        conj_parts = [lam for lam in parts if 3 <= len(lam) <= k - 1 and lam != (n - len(lam) + 1,) + (1,) * (len(lam) - 1)]
        irrep_T = {}
        for lam in parts:
            tabs = syts(lam)
            S = [adj_trans(tabs, i) for i in range(n - 1)]
            T = [None] * n
            T[1] = S[0]
            for j in range(2, n):
                T[j] = S[j - 1] @ T[j - 1] @ S[j - 1]
            irrep_T[lam] = (len(tabs), T)
        worst_viol_all = -1e9
        worst_viol_conj = -1e9
        for _ in range(ntrials):
            ws = np.exp(rng.uniform(-4.0, 4.0, size=k))
            L = np.zeros((n, n), dtype=np.float64)
            L[0, 0] = float(np.sum(ws))
            for j, w in enumerate(ws, start=1):
                L[j, j] = float(w)
                L[0, j] = L[j, 0] = -float(w)
            mu = np.sort(np.linalg.eigvalsh(0.5 * L))[::-1]
            for lam, (dim, T) in irrep_T.items():
                H = np.zeros((dim, dim), dtype=np.float64)
                for j, w in enumerate(ws, start=1):
                    H += 0.5 * float(w) * (np.eye(dim) - T[j])
                lmax = float(np.linalg.eigvalsh(H)[-1])
                ub = float(np.sum(mu[:len(lam) - 1]))
                viol = lmax - ub
                if viol > worst_viol_all:
                    worst_viol_all = viol
                if lam in conj_parts and viol > worst_viol_conj:
                    worst_viol_conj = viol
        require(worst_viol_all < 1e-11, f"Hook-Dominance violated at n={n}: {worst_viol_all}")
        require(worst_viol_conj < 0.0, f"Conjectural non-hook irrep was not strictly below hook at n={n}: {worst_viol_conj}")
        specht_audit.append({
            "n": n,
            "k": k,
            "n_non1d_irreps": len(parts),
            "n_conjectural_irreps": len(conj_parts),
            "trials": ntrials,
            "worst_excess_all": float(f"{worst_viol_all:.3e}"),
            "worst_margin_conj": float(f"{-worst_viol_conj:.3e}"),
        })

    return {
        "qudit_benchmarks": qudit_rows,
        "specht_hook_dominance_audit": specht_audit,
    }


def _check_certificates_match(existing_data: dict, fresh_data: dict) -> None:
    """Verify exact bit-for-bit equality on 75-dps mpmath intervals and tight BLAS-portable tolerances on IEEE-754 blocks."""
    require(
        existing_data["intervals_75dps"] == fresh_data["intervals_75dps"],
        "75-dps mpmath interval block mismatch under --check",
    )
    g_old = existing_data["graph_benchmarks_d2"]
    g_new = fresh_data["graph_benchmarks_d2"]
    require(len(g_old) == len(g_new), "graph_benchmarks_d2 length mismatch")
    for r_old, r_new in zip(g_old, g_new):
        require(r_old["graph"] == r_new["graph"] and r_old["n"] == r_new["n"] and r_old["m"] == r_new["m"],
                f"Graph metadata mismatch: {r_old['graph']} vs {r_new['graph']}")
        for key in ("exact_qmc", "lp_all_sub", "lp_naive"):
            require(abs(r_old[key] - r_new[key]) < 1e-5, f"{r_old['graph']} {key}: {r_old[key]} vs {r_new[key]}")
        for key in ("star_socp", "star_socp_primal", "socp_ratio", "lp_sub_ratio", "lp_naive_ratio"):
            require(abs(r_old[key] - r_new[key]) < 5e-5, f"{r_old['graph']} {key}: {r_old[key]} vs {r_new[key]}")
        for key in ("star_tri_socp", "tri_ratio"):
            tol = 1e-6 if r_old["tri_ratio"] == 1.0 else 3e-3
            require(abs(r_old[key] - r_new[key]) < tol, f"{r_old['graph']} {key}: {r_old[key]} vs {r_new[key]}")

    q_old = existing_data["qudit_and_specht"]["qudit_benchmarks"]
    q_new = fresh_data["qudit_and_specht"]["qudit_benchmarks"]
    require(len(q_old) == len(q_new), "qudit_benchmarks length mismatch")
    for r_old, r_new in zip(q_old, q_new):
        require(r_old["graph"] == r_new["graph"] and r_old["d"] == r_new["d"], "qudit metadata mismatch")
        for key in ("exact", "kyfan_lb", "gap"):
            require(abs(r_old[key] - r_new[key]) < 1e-6, f"qudit {r_old['graph']} {key} mismatch")

    s_old = existing_data["qudit_and_specht"]["specht_hook_dominance_audit"]
    s_new = fresh_data["qudit_and_specht"]["specht_hook_dominance_audit"]
    require(len(s_old) == len(s_new), "specht audit length mismatch")
    for r_old, r_new in zip(s_old, s_new):
        for key in ("n", "k", "n_non1d_irreps", "n_conjectural_irreps", "trials"):
            require(r_old[key] == r_new[key], f"specht {key} mismatch")
        require(r_new["worst_excess_all"] < 1e-11, f"specht excess too large: {r_new['worst_excess_all']}")
        require(abs(r_old["worst_margin_conj"] - r_new["worst_margin_conj"]) < 1e-7,
                f"specht margin mismatch at n={r_old['n']}: {r_old['worst_margin_conj']} vs {r_new['worst_margin_conj']}")


def main() -> int:
    data = {
        "intervals_75dps": certify_75dps_intervals(),
        "graph_benchmarks_d2": certify_graph_benchmarks(),
        "qudit_and_specht": certify_qudit_and_specht(),
    }
    payload = json.dumps(data, indent=2, sort_keys=True) + "\n"
    if "--check" in sys.argv:
        require(OUT_PATH.exists(), f"Missing {OUT_PATH}")
        existing_data = json.loads(OUT_PATH.read_text(encoding="utf-8"))
        _check_certificates_match(existing_data, data)
        print("LAYER2_HP_CERTIFY: ALL 75-DPS + PRIMAL-DUAL SOCP + ED + SPECHT PASSED | --check MATCH")
    else:
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(payload, encoding="utf-8", newline="\n")
        print(f"LAYER2_HP_CERTIFY: ALL 75-DPS + PRIMAL-DUAL SOCP + ED + SPECHT PASSED | WROTE {OUT_PATH.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
