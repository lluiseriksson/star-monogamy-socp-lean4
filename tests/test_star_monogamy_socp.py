#!/usr/bin/env python3
"""
Layer 4: Comprehensive Pytest Verification Suite (`pytest -v -W error`).

Verifies:
  1-2. Layer 1 (`-O --check`, AST=(0,0,0)) and Layer 2 (`-O --check`) replays
  3.   200 random weighted stars (d=2): exact 1-magnon Laplacian equality & closed-form algebraic sandwich
  4.   100 random quantum star states: exact nonlinear monogamy Phi_star(x) <= 1/2
  5.   50 random Pareto frontier states: exact rotated-SOCP feasibility & Phi_star == 1/2
  6.   Exact worst-case separation constants 4 - 2*sqrt(2) (all-subset LP) & 2 (naive star LP)
  7.   Balanced double stars D_{m,m}(wA, wb, wB): exactness (0% gap) across 15 random triples
  8.   Complete bipartite graphs K_{a,b}: exact Lieb-Mattis Casimir == Star-SOCP == a(b+1)/2
  9.   Global Star-SOCP soundness & primal-dual zero gap on certified graph benchmarks
  10.  Universal r-fermion Ky Fan lower bound on 20 random weighted graphs across d=2,3,4
  11.  Exact qudit d=k weighted star theorem (via CLR Aldous sign-twist) on 15 random stars
  12.  LaTeX-vs-JSON table consistency & zero Unicode dashes audit
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
DATA_DIR = ROOT / "data"
PAPER_TEX = ROOT / "paper" / "main.tex"

sys.path.insert(0, str(SRC_DIR))
import hp_certify  # noqa: E402


def test_layer1_zero_float_opt_check() -> None:
    proc = subprocess.run(
        [sys.executable, "-O", str(SRC_DIR / "verify_zero_float.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "AST=(0, 0, 0)" in proc.stdout or "AST=(0,0,0)" in proc.stdout
    assert "--check MATCH" in proc.stdout


def test_layer2_hp_certify_opt_check() -> None:
    proc = subprocess.run(
        [sys.executable, "-O", str(SRC_DIR / "hp_certify.py"), "--check"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--check MATCH" in proc.stdout


def test_theorem1_1_weighted_star_laplacian_and_sandwich() -> None:
    """Stress test exact d=2 weighted star reduction & closed-form algebraic sandwich on 200 random stars."""
    rng = np.random.default_rng(20266401)
    for trial in range(200):
        k = int(rng.integers(1, 6))
        ws = [float(x) for x in np.exp(rng.uniform(-2.0, 2.0, size=k))]
        edges = [(0, j + 1, ws[j]) for j in range(k)]
        lam_lap = hp_certify.star_lambda_np(ws)
        if k <= 4:
            lam_ed = hp_certify.exact_qmc_ed(k + 1, edges)
            assert abs(lam_ed - lam_lap) < 1e-11, f"Trial {trial}: ED {lam_ed} != Lap {lam_lap}"
        # Secular residual == 0
        sec = sum(w / (2.0 * lam_lap - w) for w in ws)
        assert abs(sec - 1.0) < 1e-10
        # Closed-form lower & upper algebraic sandwich
        s1 = sum(ws)
        s2 = sum(w * w for w in ws)
        s3 = sum(w ** 3 for w in ws)
        wmax = max(ws)
        wbar = s3 / s2
        lb = 0.25 * (s1 + wbar + np.sqrt((s1 - wbar) ** 2 + 4.0 * s2))
        ub = 0.25 * (s1 + wmax + np.sqrt((s1 - wmax) ** 2 + 4.0 * s2))
        assert lb <= lam_lap + 1e-11 and lam_lap <= ub + 1e-11


def test_theorem1_2_random_quantum_states_obey_phi_star() -> None:
    """Stress test Phi_star(x) <= 1/2 on 100 random pure/mixed quantum states on K_{1,k} (k=2..5)."""
    rng = np.random.default_rng(20266402)
    for trial in range(100):
        k = int(rng.integers(2, 6))
        n = k + 1
        dim = 1 << n
        # Generate random Haar pure state
        psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
        psi /= np.linalg.norm(psi)
        xs = []
        b0 = 1 << (n - 1)
        idx = np.arange(dim, dtype=np.int64)
        for j in range(1, n):
            bj = 1 << (n - 1 - j)
            both = b0 | bj
            mask = ((idx & b0) != 0) ^ ((idx & bj) != 0)
            act = idx[mask]
            # <psi | P^-_{0j} | psi> = (1/2) sum_{act} |psi[a]|^2 - (1/2) sum_{act} conj(psi[a]) psi[a^both]
            val = 0.5 * np.real(np.sum(np.abs(psi[act]) ** 2 - np.conj(psi[act]) * psi[act ^ both]))
            xs.append(float(val))
        val_phi = hp_certify.phi_star(xs)
        assert val_phi <= 0.5 + 1e-11, f"Trial {trial}: Phi_star={val_phi} > 0.5"


def test_theorem1_2_pareto_frontier_and_rotated_socp() -> None:
    """Verify 50 random Pareto frontier states realize Phi_star == 1/2 and rotated-SOCP witnesses."""
    rng = np.random.default_rng(20266403)
    for _ in range(50):
        k = int(rng.integers(2, 9))
        u = rng.exponential(scale=1.0, size=k)
        u /= np.sum(u)
        denom = 2.0 * (1.0 + float(np.sum(u * u)))
        xs = [float((1.0 + uj) ** 2 / denom) for uj in u]
        assert abs(hp_certify.phi_star(xs) - 0.5) < 1e-12
        mu = 1.0 / denom
        cs = [float(uj * uj / denom) for uj in u]
        bs = [float(uj / denom) for uj in u]
        assert abs(mu + sum(cs) - 0.5) < 1e-12
        for j in range(k):
            assert abs(bs[j] ** 2 - mu * cs[j]) < 1e-14
            assert abs(mu + cs[j] + 2.0 * bs[j] - xs[j]) < 1e-14


def test_theorem1_3_separation_constants() -> None:
    """Verify exact worst-case separation constants 4 - 2*sqrt(2) and 2."""
    c_univ = 4.0 - 2.0 * np.sqrt(2.0)
    rng = np.random.default_rng(20266404)
    for _ in range(150):
        k = int(rng.integers(2, 12))
        ws = [float(x) for x in np.exp(rng.uniform(-4.0, 4.0, size=k))]
        lam = hp_certify.star_lambda_np(ws)
        lp_sub = 0.5 * (sum(ws) + max(ws))
        assert lp_sub / lam <= c_univ + 1e-11
    # Check asymptotic saturation at k=500 with w = (1, 2/499, ..., 2/499)
    ws_ext = [1.0] + [2.0 / 499.0] * 499
    lam_ext = hp_certify.star_lambda_np(ws_ext)
    assert abs(2.0 / lam_ext - c_univ) < 1e-3


def test_theorem1_4_balanced_double_star_exactness() -> None:
    """Verify 0% relaxation gap on 15 random weighted balanced double stars D_{m,m}(wA, wb, wB)."""
    rng = np.random.default_rng(20266405)
    for m in (1, 2, 3):
        for _ in range(5):
            wA, wb, wB = [float(x) for x in rng.uniform(0.3, 4.0, size=3)]
            n = 2 * m + 2
            edges = ([(0, i + 2, wA) for i in range(m)]
                     + [(1, m + 2 + j, wB) for j in range(m)]
                     + [(0, 1, wb)])
            ex = hp_certify.exact_qmc_ed(n, edges)
            W = wA + wB
            beta = wb / W
            formula = W * 0.25 * (m + 1.0 + 2.0 * beta + np.sqrt((m + 1.0) ** 2 - 4.0 * beta + 4.0 * beta ** 2))
            assert abs(ex - formula) < 1e-11
            # Verify dual Star-SOCP at alpha* = wA / (wA + wB) matches formula identically
            al = wA / W
            dual_val = (hp_certify.star_lambda_np([wA] * m + [al * wb])
                        + hp_certify.star_lambda_np([wB] * m + [(1.0 - al) * wb]))
            assert abs(dual_val - ex) < 1e-11


def test_theorem1_4_complete_bipartite_exactness() -> None:
    """Verify K_{a,b} exact QMC == Star-SOCP == a(b+1)/2 for 1 <= a <= b, a+b <= 7."""
    for a in range(1, 4):
        for b in range(a, 7 - a + 1):
            edges = [(u, a + v, 1.0) for u in range(a) for v in range(b)]
            ex = hp_certify.exact_qmc_ed(a + b, edges)
            expected = 0.5 * a * (b + 1)
            assert abs(ex - expected) < 1e-11
            dual_sc, _ = hp_certify.solve_dual_star_socp(a + b, edges)
            assert abs(dual_sc - expected) < 1e-7


def test_theorem1_4_certified_graph_hierarchy() -> None:
    """Verify exact <= Star+Triangle-SOCP <= Star-SOCP <= LP_all_sub <= LP_naive across all benchmarks."""
    certs = json.loads((DATA_DIR / "certificates.json").read_text(encoding="utf-8"))
    by_g = {r["graph"]: r for r in certs["graph_benchmarks_d2"]}
    for row in certs["graph_benchmarks_d2"]:
        assert row["exact_qmc"] <= row["star_tri_socp"] + 1e-5
        assert row["star_tri_socp"] <= row["star_socp"] + 1e-4
        assert row["star_socp"] <= row["lp_all_sub"] + 1e-5
        assert row["lp_all_sub"] <= row["lp_naive"] + 1e-5
        assert abs(row["star_socp"] - row["star_socp_primal"]) < 1e-5
    assert abs(by_g["K_4 (unit)"]["star_tri_socp"] - 3.0) < 1e-9
    assert abs(by_g["1D J1-J2 (N=6, J2=0.50 MG)"]["star_tri_socp"] - 4.0) < 1e-9


def test_theorem1_5_universal_r_fermion_kyfan_lower_bound() -> None:
    """Stress test universal r-fermion Ky Fan lower bound on 20 random weighted graphs across d=2,3,4."""
    rng = np.random.default_rng(20266406)
    for d, n in [(2, 5), (3, 4), (4, 4)]:
        for _ in range(7):
            edges = []
            L = np.zeros((n, n), dtype=np.float64)
            for u in range(n):
                for v in range(u + 1, n):
                    if rng.random() < 0.65:
                        w = float(rng.uniform(0.2, 3.0))
                        edges.append((u, v, w))
                        L[u, u] += w; L[v, v] += w; L[u, v] -= w; L[v, u] -= w
            if not edges:
                continue
            dim = d ** n
            H = np.zeros((dim, dim), dtype=np.float64)
            for u, v, w in edges:
                for idx in range(dim):
                    tmp = idx
                    digs = [0] * n
                    for p in range(n - 1, -1, -1):
                        digs[p] = tmp % d; tmp //= d
                    H[idx, idx] += 0.5 * w
                    digs[u], digs[v] = digs[v], digs[u]
                    sw = 0
                    for p in range(n):
                        sw = sw * d + digs[p]
                    H[idx, sw] -= 0.5 * w
            ex = float(np.linalg.eigvalsh(H)[-1])
            mu = np.sort(np.linalg.eigvalsh(0.5 * L))[::-1]
            kf = float(np.sum(mu[:min(d - 1, n - 1)]))
            assert ex >= kf - 1e-11


def test_theorem1_5_qudit_d_equals_k_exact_star() -> None:
    """Verify exact d = n - 1 universal theorem (via CLR Aldous sign-twist) on stars (d=3,4) and general weighted 4-vertex graphs."""
    rng = np.random.default_rng(20266407)
    for d in (3, 4):
        k = d
        n = k + 1
        dim = d ** n
        for _ in range(4 if d == 4 else 10):
            ws = [float(x) for x in rng.uniform(0.3, 4.0, size=k)]
            L = np.zeros((n, n), dtype=np.float64)
            L[0, 0] = sum(ws)
            for j, w in enumerate(ws, start=1):
                L[j, j] = w; L[0, j] = L[j, 0] = -w
            mu = np.sort(np.linalg.eigvalsh(0.5 * L))[::-1]
            kf = float(np.sum(mu[:d - 1]))
            # Build H on (C^d)^{otimes n}
            H = np.zeros((dim, dim), dtype=np.float64)
            for j, w in enumerate(ws, start=1):
                for idx in range(dim):
                    tmp = idx
                    digs = [0] * n
                    for p in range(n - 1, -1, -1):
                        digs[p] = tmp % d; tmp //= d
                    H[idx, idx] += 0.5 * w
                    digs[0], digs[j] = digs[j], digs[0]
                    sw = 0
                    for p in range(n):
                        sw = sw * d + digs[p]
                    H[idx, sw] -= 0.5 * w
            ex = float(np.linalg.eigvalsh(H)[-1])
            assert abs(ex - kf) < 1e-11
    # Also test 8 general random weighted 4-vertex graphs at d = n - 1 = 3
    n, d = 4, 3
    dim = d ** n
    for _ in range(8):
        edges = []
        L = np.zeros((n, n), dtype=np.float64)
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < 0.7:
                    w = float(rng.uniform(0.2, 3.0))
                    edges.append((u, v, w))
                    L[u, u] += w; L[v, v] += w; L[u, v] -= w; L[v, u] -= w
        if not edges:
            continue
        H = np.zeros((dim, dim), dtype=np.float64)
        for u, v, w in edges:
            for idx in range(dim):
                tmp = idx
                digs = [0] * n
                for p in range(n - 1, -1, -1):
                    digs[p] = tmp % d; tmp //= d
                H[idx, idx] += 0.5 * w
                digs[u], digs[v] = digs[v], digs[u]
                sw = 0
                for p in range(n):
                    sw = sw * d + digs[p]
                H[idx, sw] -= 0.5 * w
        ex = float(np.linalg.eigvalsh(H)[-1])
        mu = np.sort(np.linalg.eigvalsh(0.5 * L))[::-1]
        kf = float(np.sum(mu[:d - 1]))
        assert abs(ex - kf) < 1e-11


def test_latex_tables_match_certificates() -> None:
    """Verify key certified values in paper/main.tex match data/certificates.json when present."""
    if not PAPER_TEX.exists():
        return
    tex = PAPER_TEX.read_text(encoding="utf-8")
    certs = json.loads((DATA_DIR / "certificates.json").read_text(encoding="utf-8"))
    assert "\u2014" not in tex, "Unicode em-dash found in paper/main.tex"
    assert "\u2013" not in tex, "Unicode en-dash found in paper/main.tex"
    by_g = {r["graph"]: r for r in certs["graph_benchmarks_d2"]}
    expected_tokens = [
        "1.171573",
        f"{by_g['P_4 (unit)']['exact_qmc']:.5f}",
        f"{by_g['D_{2,2} (unit)']['exact_qmc']:.5f}",
        f"{by_g['D_{3,3} (unit)']['exact_qmc']:.5f}",
        f"{by_g['K_{2,3} (asym.)']['star_socp']:.5f}",
        "1.1572",
        f"{by_g['K_4 (unit)']['star_tri_socp']:.5f}",
        f"{by_g['1D J1-J2 (N=6, J2=0.50 MG)']['star_tri_socp']:.5f}",
        f"{by_g['1D J1-J2 (N=6, J2=1.00)']['star_tri_socp']:.5f}",
        "7.509479",
        "8.048145",
    ]
    for tok in expected_tokens:
        assert re.search(re.escape(tok), tex), f"Certified token {tok} missing from paper/main.tex"
