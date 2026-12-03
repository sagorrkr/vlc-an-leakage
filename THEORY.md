# Theory: statements and proofs

This file collects the statements and proofs behind the rate bounds, the first-order leakage law and the position-accuracy requirement used in the study.

**For readers who skip the maths.** We bound, from both sides, how much rate the legitimate user (Bob) keeps when
artificial noise (AN) leaks into his receiver because his position or tilt is slightly wrong. The main messages:
1. Bob's rate can never exceed a ceiling set by geometry and the AN level, however bright the light or good the
   receiver.
2. A simple formula predicts his average rate.
3. That formula breaks where the first-order leak vanishes (corners, "channel twins").

## Model
**Bob's received signal**, normalised to unit noise:

  Y = aS + Σ_{j} b_j T_j + Z.

- S and the T_j are independent and uniform on [−1, 1]; Z ~ N(0, 1).
- Data amplitude: a = k_B|hᵀw|.
- Leak streams: b_j = k_B·t·|n_jᵀh| = k_B·t·|n_jᵀΔh|, because n_jᵀĥ = 0 (N is an orthonormal basis of ĥ^⊥ and
  h = ĥ + Δh).
- Leak power: v = Σ b_j²/3 = k_B²t²q/3, with q = ‖NᵀΔh‖².
- Rates: R_B = I(S; Y) and J(a) = I(S; aS + Z).
- Streams with b_j = 0 are dropped. The EPI needs densities, and a zero stream changes nothing.

**Facts used.**
| Label | Fact |
|---|---|
| F1 | Entropy-power inequality (EPI) |
| F2 | The Gaussian maximises entropy for a given variance |
| F3 | h(cU) = log₂(2c) for U uniform on [−1, 1] |
| F4 | Adding an independent variable never lowers entropy |
| F5 | A variable supported on an interval of length ℓ has h ≤ log₂ ℓ |
| F6 | Data processing |

---

## Theorem 1 (two-sided bound at any SNR, for any channel error)

  L(a, v) := ½log₂(1 + 4a²/(2πe(1 + v)))  ≤  R_B  ≤  U(a, v) := min{ J(a), ½log₂(2πe(a²/3 + 1 + v)) − ½log₂(12v + 2πe) }.

**Proof.** Write W = Σ b_jT_j + Z, so R_B = h(Y) − h(W).

*Lower bound.*
1. By F1 and F3, 2^{2h(Y)} ≥ 4a² + 2^{2h(W)}.
2. So R_B ≥ ½log₂(1 + 4a²·2^{−2h(W)}).
3. This decreases as h(W) grows, and h(W) ≤ ½log₂(2πe(1 + v)) by F2.

*Upper bound.*
1. h(Y) ≤ ½log₂(2πe·Var Y) by F2.
2. 2^{2h(W)} ≥ Σ 4b_j² + 2πe = 12v + 2πe by F1 over all terms.
3. R_B ≤ J(a) by F6, since S → aS + Z → Y. ∎

**Note.** The two bounds can be up to about 0.51 bits apart at finite SNR. Do not quote "0.25 bits" for Theorem 1.

---

## Corollary 1 (an SNR-free ceiling that holds at every SNR)
Write α = |hᵀw|, β_j = t|n_jᵀΔh|, L = Σ_j β_jT_j, q = Σβ_j²/t², and assume q > 0.

**(a) Ceiling at every SNR.** For every k_B,

  R_B ≤ I(S; αS + L) ≤ log₂(2(α + Σ_jβ_j)) − ½log₂(4t²q).

**(b) The limit.** R_B increases with k_B, and

  ½log₂(1 + 12α²/(2πe·t²q))  ≤  lim_{k_B→∞} R_B = I(S; αS + L)  ≤  log₂(2(α + Σβ_j)) − ½log₂(4t²q).

**Proof.**
1. Dividing Y by k_B gives R_B = I(S; X + Z/k_B), with X = αS + L.
2. Adding the independent noise Z/k_B is a degradation, so by F6, R_B ≤ I(S; X), and R_B increases with k_B.
3. The upper bound on I(S; X):
   - h(X) ≤ log₂(2(α + Σβ_j)) by F5;
   - h(L) ≥ ½log₂(Σ 4β_j²) by F1 and F3.

   This proves (a).
4. The limit exists by monotonicity and is ≤ I(S; X).
5. Lower semicontinuity of mutual information under weak convergence gives lim ≥ I(S; X), so the limit is I(S; X).
   (Alternatively: L has a bounded density with finite variance, so the differential entropies converge;
   Godavarti & Hero, IEEE Trans. Inf. Theory 50(1), 2004.)
6. The lower bound in (b):
   - h(αS + L) ≥ ½log₂(4α² + 2^{2h(L)}) by F1 and F3;
   - h(L) ≤ ½log₂(2πe·t²q/3) by F2.

   This gives I(S; X) ≥ ½log₂(1 + 12α²/(2πe·t²q)). ∎

**About the gap.**
- When α ≫ Σβ_j, the bracket in (b) narrows to ½log₂(πe/6) + log₂(1 + Σβ_j/α) ≈ 0.2546 + log₂(1 + Σβ_j/α) bits.
  This is **at least** 0.2546.
- In our cases it was a median of 0.31 bits, and at most about 1.02 bits.

**Meaning.** However bright the light or good the receiver, Bob cannot exceed (a). That ceiling is set by the geometry
(α, q) and the AN level t alone.

---

## Corollary 2 (an approximation to the averaged ceiling for Gaussian errors)
**Assumptions.**
- A1. The error δ ∈ ℝ^k is N(0, Σ).
- A2. The leak is linearised: q ≈ δᵀMδ, with M = JacᵀNNᵀJac.
- A3. The data gain α is replaced by |ĥᵀw|.

Let μ_i be the eigenvalues of Σ^{1/2}MΣ^{1/2}, with at least one μ_i > 0.

**Statement.** Averaging the high-SNR lower expression log₂(2α) − ½log₂(2πe·t²q/3) gives

  C_L = log₂(2|ĥᵀw|/t) − ½log₂(2πe/3) − E[ln δᵀMδ]/(2 ln 2),

  E[ln δᵀMδ] = ∫₀^∞ ( e^{−s} − ∏_i(1 + 2μ_i s)^{−1/2} ) ds/s.

For k = 2: E[ln δᵀMδ] = 2 ln((√μ₁ + √μ₂)/2) + ln 2 − γ.

**Proof.**
1. For x > 0, ln x = ∫₀^∞ (e^{−s} − e^{−sx}) ds/s.
2. Since ∫₀^∞ |e^{−s} − e^{−sx}| ds/s = |ln x| and E|ln δᵀMδ| < ∞ when some μ_i > 0, Fubini's theorem allows
   exchanging E and ∫.
3. E e^{−s·Σμ_i z_i²} = ∏(1 + 2μ_i s)^{−1/2}. ∎

**Status and limits.**
- C_L is an **approximation** (by A2 and A3), not a bound.
- If M = 0 (exact first-order nulling), then E ln q = −∞ and there is **no first-order ceiling**. Second-order leakage
  then decides, and the law should not be used. This corner case occurs when the true channel nearly coincides with the estimate in the AN directions.

**Remark (geometric-mean plug-in).** Replacing q by its geometric mean exp(E ln q) in Bob's rate,

  J(a / √(1 + k_B²t²·exp(E ln q)/3)),

gives a one-line design rule.

---

## Proposition 1 (first-order positioning-accuracy requirement)
**Setup.**
- Position error δ = s·ζ, with ζ ~ N(0, Σ_shape).
- Under A2 and A3, write G(s) = E_ζ[L(a, k_B²t²s²ζᵀMζ/3)].

**Statement (first-order).**
- G is non-increasing in s.
- s*(R*) = sup{s : G(s) ≥ R*} meets E[R_B] ≥ R* to first order, i.e. under A2 and A3.

**Conservative closed form at any SNR.** Since ½log₂(1 + x) ≥ ½log₂ x,

  G(s) ≥ G_cons(s) = ½log₂(4a²/(2πe)) − E[ln(1 + c q)]/(2 ln 2),  with c = k_B²t²s²/3,

  E[ln(1 + c q)] = ∫₀^∞ e^{−u}(1 − ∏_i(1 + 2cμ_i u)^{−1/2}) du/u.

- s*_cons solves G_cons = R*, and s*_cons ≤ s*.
- The explicit high-SNR formula over-states s* and is unsafe at the SNR used here. It is kept only as an asymptote.

**Validity conditions.** These are checkable with 4 channel evaluations. They were fixed before the main runs. The requirement is used only when all three hold:
1. κ_a = s*·√(wᵀJacΣ_shapeJacᵀw) / |ĥᵀw| ≤ 0.15. The data gain must change little.
2. ρ_lin ≤ 2: the exact leak, at ±2s*·σ along the principal axes of Σ_shape, is within a factor 2 of the linear one
   (the leak is close to linear).
3. The 2s*σ_max error ellipse does not reach a wall, since positions are clipped at walls.


**Rigorous version (needs channel evaluations).** By Theorem 1, E_δ[L(a(δ), v_exact(δ))] is always a lower bound on
E[R_B], with no linearisation.
