# Exact Weighted Star Monogamy for Quantum Max *d*-Cut

**Ky Fan Laplacian Duality, Rotated Second-Order Cone Marginals, and Balanced Double-Star Exactness**

Author: **Lluis Eriksson** (Independent Researcher, Östersund, Sweden)

---

## Overview

This repository provides the full manuscript (`paper/main.tex`, `paper/main.pdf`) and a four-layer machine-checked verification suite for our exact conic and spectral theory of weighted star monogamy in Quantum Max-Cut (QMC, $d=2$) and Quantum Max $d$-Cut ($d \ge 2$).

### Main Results Verified Here

1. **Theorem 1.1 (Exact Weighted Star Spectrum & Sharp Algebraic Sandwich):** On any weighted star $K_{1,k}(w)$, $\lambda_{\max}(H_{\mathrm{QMC}}(K_{1,k}, w)) = \lambda_{\max}(\tfrac{1}{2}L(K_{1,k}, w)) = \lambda^*(w)$, the unique root $> \tfrac{1}{2}w_{\max}$ of $\sum_{w_j>0} \frac{w_j}{2\lambda - w_j} = 1$, enclosed by a closed-form algebraic sandwich using $S_p = \sum_j w_j^p$ that is exact at uniform weights and to $O(1)$ order in the heavy-edge limit.
2. **Theorem 1.2 (Exact Nonlinear Star-Monogamy Body & Rotated-SOCP Characterization):** Four-way equivalence characterizing the downward hull $\mathcal{M}_k^\downarrow$ of the exact $k$-leaf star singlet marginal body via
   $$\Phi_{\mathrm{star}}(x) := \min_{t \ge 0}\Bigl\{t^2 + \sum_{j=1}^k (\sqrt{x_j} - t)_+^2\Bigr\} \le \frac{1}{2}$$
   (evaluated in $O(k\log k)$ via active-prefix closed form; elliptic arc $x_1 + x_2 - \sqrt{x_1 x_2} \le \tfrac{3}{4}$ at $k=2$) and an exact $O(k)$-size rotated second-order cone (SOCP) formulation, with explicit $1$-magnon Pareto-frontier states $|\psi(u)\rangle$.
3. **Theorem 1.3 (Exact Worst-Case Separation Constants):** On weighted stars $K_{1,k}$, $\sup \mathrm{LP}_{\mathrm{star}} / \mathrm{SOCP}_{\mathrm{star}} = 2$, while even the exponential $2^k - 1$ all-subset polymatroid star LP suffers the exact worst-case overestimation constant $4 - 2\sqrt{2} \approx 1.171573$.
4. **Theorem 1.4 (Global Star-SOCP Duality, Exact Graph Families & Majumdar--Ghosh Closure):** Linear-size ($|V|+5|E|$ variables, $2|E|$ 3D rotated cones) global relaxation $\mathrm{SOCP}_{\mathrm{star}}(G,w)$ dual to optimal Anderson weighted-star edge splitting; exact ($0\%$ gap) on disjoint weighted stars, unweighted complete bipartite graphs $K_{a,b}$, and weighted balanced double stars $D_{m,m}(w_A, w_b, w_B)$ (including arbitrary weighted $P_4$ at $m=1$); and Star+Triangle-SOCP exactness on every weighted $K_3$, unweighted $K_4$, and every even-$N$ open ($\frac{3N-2}{4}$) or periodic ($\frac{3N}{4}$) Majumdar--Ghosh chain.
5. **Theorem 1.5 & Conjecture 1.6 (Qudit Quantum Max $d$-Cut):** Explicit $r$-color Slater determinant embedding intertwining the additive compound derivation $d\Gamma_r(\tfrac{1}{2}L(G,w))$ to prove the universal Ky Fan lower bound $\lambda_{\max}(H_{\mathrm{swap}}^{(d)}(G,w)) \ge \sum_{a=1}^{\min(d-1,|V|-1)} \mu_a(\tfrac{1}{2}L(G,w))$ on every weighted graph; exact equality for $d=2$ weighted stars, $d \ge |V|-1$ on every weighted graph (via Caputo--Liggett--Richthammer sign-twist duality), and all unit-weight stars (via Jucys--Murphy contents); plus Conjecture 1.6 for $3 \le d \le k-1$ audited across all $27$ non-1D Specht modules of $S_5, S_6, S_7$ ($240$ extreme weight trials, strictly positive margin $\ge +1.29\times 10^{-5}$ on all $10$ conjectural non-hook irreps).

---

## Four-Layer Verification Architecture

| Layer | File | What It Certifies | Command |
|---|---|---|---|
| **Layer 1** | `src/verify_zero_float.py` | 10/10 exact SymPy algebraic identities with strict `AST=(0,0,0)` (zero floats) | `python -O src/verify_zero_float.py --check` |
| **Layer 2** | `src/hp_certify.py` | 75-dps `mpmath.iv` interval tables, primal--dual SOCP ($<10^{-5}$ gap), ED, and 240-trial Specht audit | `OPENBLAS_NUM_THREADS=1 python -O src/hp_certify.py --check` |
| **Layer 3** | `lean/StarMonogamySocp/CoreAlgebra.lean` | 37/37 auxiliary universal integer & cleared-denominator algebraic theorems in pure-`Init` Lean 4.36.0 (`['Quot.sound', 'propext']`, 0 `sorry`, 0 `native_decide`) | `cd lean && lake build --wfail && cd .. && python src/audit_lean_axioms.py` |
| **Layer 4** | `tests/test_star_monogamy_socp.py` | 12/12 `pytest -v -W error` randomized stress & LaTeX-vs-JSON consistency checks | `OPENBLAS_NUM_THREADS=1 pytest -v -W error` |

---

## License

MIT License — see [LICENSE](LICENSE).
