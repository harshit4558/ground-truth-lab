# Addendum: D-151 joint rule applied to E0b v2, E0b v2 M = 12,000 and E0b-T

**Date:** 2026-12-21. **Authority:** D-151 (rule), E0b-J pre-registered outcome "rule ADOPT", D-152 (owner confirmation).
**Source of every number:** `reports/p0/joint_rule.md` §2.2 (Part E) and `reports/p0/joint_rule_results.json`; independently re-computed in results review 19.

**Scope (S4).** Results describe in-principle learnability in the simulator, not evidence that a model can learn it.

## 1. What this addendum is and is not
- It **re-scores** the guess-side JOINT verdicts of three frozen studies with the D-151 rule (conditional guess lower CI ≥ 0.75, instead of the D-142 loading ≥ 0.3).
- It **does not change** any frozen criterion, pre-registered outcome or frozen text. In particular:
  - E0b v2 and M12: **HP0-2 stays FAIL**, as frozen.
  - The frozen M12 consequence stands: **μ_T and g remain nuisance variables**, excluded from identification claims (D-152 (3): owner kept this).
  - E0b-T's frozen sensitivity verdicts are unchanged.
- From E0c onward, reports use D-151 verdicts. Papers that cite these three studies report D-151 verdicts, with this change disclosed.

## 2. Changed cells (6 of 4,433)
4,433 = 2,340 (E0b v2) + 173 (M12) + 1,920 (E0b-T) variable-cells.

| Study | Cell | Frozen verdict | D-151 verdict | Why |
|---|---|---|---|---|
| E0b v2 | A K cylinder press F, ζ | joint only | inconclusive | conditional lower CI 0.741 (pair 0.952) |
| E0b v2 | A G cylinder press F, ζ | joint only | inconclusive | conditional lower CI 0.737 |
| E0b v2 | P G box strike+lift F, log g | not identifiable | inconclusive ("joint possible") | pair certified (0.993); conditional lower CI 0.668 |
| M12 | A G box lift F, log g | inconclusive | **joint only (with log m)** | conditional lower CI 0.838; loading 0.12 had excluded it |
| M12 | A G cylinder lift F, log g | inconclusive | **joint only (with log m)** | conditional lower CI 0.845 |
| E0b-T T0 | P K cylinder drop+press F, ζ | inconclusive (calibration) | **joint only** | conditional lower CI 0.966 |

All other cells keep their frozen verdict.

## 3. Qualifications to frozen claims
1. **E0b v2 claim 5** (`identifiability_matrix_v2.md` line 161: "ζ is joint only with τ (press F and press pairs)"). Under D-151 the two expected-noise cylinder press ζ cells are **inconclusive, near the conditional bar** (estimates 0.762 and 0.767; lower CIs 0.737 and 0.741 at 6,000 objects). They are not shown "not joint"; the claim holds for the box and pair cells, not these two.
2. **E0b v2's "fragile ζ joint" remark** (same line, loading 0.32–0.36 near the 0.3 cut-off). The loading cut-off no longer applies. The fragility moves to the cluster gate (F-48, below).
3. **Gravity (M12).** log g is joint only with log m in the two A G lift fits (consistent with the m·g structure of lift force; no closed-form check). This is reported as a **finding (F-46), not an identification claim**: g stays a nuisance variable. The three P-part box g fits were not re-run at M12 (v2 lower CIs 0.665–0.723).
4. **M12 HP0-2, descriptive only:**

   | | (a) definite, rule i / ii | (b) variables failing |
   |---|---|---|
   | Frozen | 164 / 162 of 188 | μ_r, μ_T, g |
   | D-151 | 165 / 164 of 188 | μ_r, μ_T |

   Rule (i)'s +1 is +2 (the two g cells) −1 (v2 A K cylinder press ζ). The outcome stays **FAIL** on μ_r and μ_T regardless.

## 4. Known remaining weakness (F-48)
Under a sentinel redraw, 13 of 1,920 E0b-T certificates flip: 9 JOINT because the cluster gate (|residual corr| > 0.8) forms or not, and 4 identifiable at the 0.75 marginal bar. JOINT verdicts in these three studies therefore carry cluster-gate sensitivity. The fix is E0c step 1 (D-152 (2)).
