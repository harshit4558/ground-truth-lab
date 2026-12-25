# E0c-1: the full-conditional joint rule (no correlation cut-off)

> **Scope (S4).** This study measures whether hidden properties are identifiable **in principle**, in the simulator, from the stated summaries and noise model. It is not evidence that any learned model will learn them.

**Status:** complete, outcome **ADOPT** (§2.1). Pre-registered and frozen before the run (§1.9).

## 1. Pre-registration

### 1.1 Why
- D-151 and the screened rule (E0c-0) decide JOINT through a cluster of partners whose |residual correlation| exceeds a cut-off (0.8, 0.6). E0c-0 showed that real correlations fill 0.5–0.9, so any cut-off has knife-edge cases (F-50).
- Pairwise correlation also misses multi-way products. For y = a + b + c + noise, each pair correlates at only about −0.5, although each variable is fully determined once the other two are known. Push force (m·μ_s·μ_T) has this form.
- **Owner decision D-154 (2026-12-25): option B**, a cut-off-free conditional on all other variables.

### 1.2 The rule (`src/gt/analysis/fullcond.py`)
Each variable j gets **two separate answers**:
1. **Marginal verdict**, about c(j | y) only: identifiable, partial, not identifiable or inconclusive. This is the D-142 rule without the judges' joint guard, because it makes no joint claim. Part E keeps the frozen near-threshold rule.
2. **Joint certificate**, *shown* or *not shown*: a guess f of θ_j from (y, true values of **all other real variables**) has lower CI ≥ 0.75. It is read only when j is not certified identifiable.

- **"Not shown" never means "not joint".** f only bounds c(j | y, θ_-j) from below.
- **What the certificate means:** j is identifiable once every other property is known. For a **Gaussian** posterior only, it also says that a combination with unit loading on j is known to within 25% of j's prior variance (unit-tested).
- **It is a weaker claim than D-151's JOINT:** the partners are "all other properties", not a named group. It is expected to apply to more cells.
- Priors are independent across variables, so θ_-j alone carries no information on θ_j. Sentinels are never partners.
- Guess settings: `robust=True` (production, D-152), except Part E, which matches the frozen default fits.

### 1.3 Design
- **Part K, known answers** (10 replicates each): round-3 suite, P10, P11, P12 (same data and stored judges as E0c-0), and two new problems in `validation_full.py`:
  - **P13, multi-way sums:** M1 3-way c(j | rest) 0.90; M2 3-way 0.70 (**a certificate is wrong**); M3 5-way 0.85; M4 3-way uniform 0.90.
  - **P14, nonlinear:** raw force 9.81·m·μ_s·μ_T + N(0, 0.1²) with E0b priors (exact conditionals 0.95, 0.87, 0.47), and a·b + N(0, 0.1²) (0.884).
- **Part S, sentinel redraws:** the 240 E0b-T fits on E0c-0's three draws, with stored robust marginals and clusters; only the full conditionals are new. About 18 jobs recompute the marginals and must match exactly.
- **Part R, resplits (the main stability test):** the 60 T1 fits, each refitted on 3 new random train/test splits with new seeds, and scored under D-151, the screened rule and this rule. T1 is used because D-148 makes it the default timing.
- **Part N, controls inside the 60 T1 fits:**
  - null: the two unobserved sentinels given every real variable (120 tests, truth 0);
  - joint: two synthetic 3-way sums added to y, with exact c(j | rest) 0.90 and 0.70.
- **Part E, descriptive:** E0b v2, M12 and E0b-T re-scored and compared with D-151. Every cell stores its marginal verdict and whether a joint certificate is shown; the summary label is joint if certified, otherwise the marginal verdict.
  - "Partial" here is a statement about the marginal only; under D-151 it also meant that no joint was suspected. So changes are split by cause: certificate gained, certificate lost, judges' guard removed, sentinel gate, other. "Guard removed" changes are **not** new evidence.

### 1.4 Criteria
| | Criterion |
|---|---|
| J1 | Validity: mean f ≤ exact c(j \| y, θ_-j) + 0.01 + 3·SE for every known-answer variable except P8 log m (exact value not computed; identifiable marginally) |
| J2 | 0 wrong answers: a wrong definite marginal verdict, or a certificate where the exact c(j \| y, θ_-j) < 0.75 |
| J3 | Certificate in ≥ 9/10 for P2 (both), P10 B1 a, B2 a, B4 a, P12 C1 a, C4 a, and all of M1, M3, M4 |
| J4 | Round-3 C1 and C2 pass on the marginal verdicts |
| T1 | Part S: certified/uncertified flips ≤ the screened rule's |
| T2 | Part R: of the variable-fits certified in any resplit, ≥ 90% are certified in all three, and this share is ≥ both D-151's and the screened rule's |
| N1 | Largest null point estimate ≤ 0.10 |
| N2 | The 0.90 joint control is certified in ≥ 95% of fits and the 0.70 control in none |

**ADOPT** if all pass; otherwise **DO NOT ADOPT**, naming the failures, and D-151 stays.
- **What ADOPT changes:** the certificate and the marginal verdict are reported this way from the next study on. No frozen outcome changes. How a joint certificate counts in HP0-2 (b) or in benchmark labels is a **separate owner decision**.
- **Not counted as evidence:** cluster-caused flips, which are zero by construction.
- **Reported next to T1 and T2, not criteria:** label changes among IDENT, JOINT and none for all three rules (a certificate can change type without a flip); the T2 share with the same label in all three resplits. If T2 passes only because of label switches, the report says so; certificate counts; the number of variable-fits; D-151 JOINTs lost.
- **Also reported:** certificates for the other known-answer variables whose exact conditional is ≥ 0.75: P7 log b (0.769), P8 log μ_T (0.801), P12 C2 a (0.776) and C5 a (0.805), and P14. They are left out of J3 because they are near the bar or nonlinear; power there is **unvalidated**.
- **Truths that change from E0c-0:** joint is now true for P8 log μ_T, P12 C2 a and P12 C5 a.

### 1.5 Predictions (ESTIMATE)
- J1, J2, J4, N1 and N2 pass. J3 passes (~85%; M3 is the hardest).
- P8 log μ_T is almost never certified (review check, §1.6). P14 μ_s and a, b are certified in some replicates only.
- T1 passes (~75%): sentinel redraws barely change f.
- T2 is the uncertain one (~55%): D-151 may hold a larger share, because its certificates need two bounds.
- Part E: joint certificates rise several-fold.
- Overall ADOPT ~45%.

### 1.6 Disclosure
- E0c-0's robust flip totals are known: D-151 34, screened 18. **T1's bar is therefore the known 18.** Resplit results are not known for any rule.
- The E0b-T data have been used in every study since E0b-T.
- Conditional guesses with exact partners are known from E0c-0 for P2, P7, P10, P11 and P12. New values: Parts S, R, N and E, P8, P13 and P14.
- **Review 22 ran development checks** on fresh seeds, not study replicates: P8 log μ_T (mean f 0.727; certified 0/16), **P14 itself** (same design; shortfalls up to 0.4; marginal verdicts 0 wrong in 24), P7 log b (lower CI 0.739, 0.746), and P13 (M1, M3, M4 certified 2/2, M2 0/2). The J2 and J3 predictions are informed by these.
- Before the freeze, single jobs were run for timing and crash checks; only timings and array lengths were printed. The analysis was tested on fake values.

### 1.7 Limitations
- "Joint" no longer says *which* partners matter, and conditioning uses true partner values, which an agent does not have.
- **The guess is weak for nonlinear conditionals:** it can fall far short of the truth. Missing certificates are expected; false ones are what J2 tests.
- T1 perturbs only sentinel columns. T2 re-splits the same 12,000 objects, so the three runs share most training rows; it is not a test on new objects.
- Known answers go up to 5-way sums; E0b has up to 8 real variables.
- The 0.75 bar remains. It is part of this project's definition of "identifiable".

### 1.8 Independent pre-freeze review (`CLAUDE.md` checkpoint 1), 2026-12-25 (review 22)
A fresh subagent that saw only the files confirmed the exact truths by independent quadrature, the pairing, seeds and splits, and that the analysis runs. Verdict: not ready to freeze. All findings were accepted:

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | BLOCKER | A failed lower bound was read as "not joint"; J2 would almost surely fail on P8 log μ_T | Two separate answers (§1.2) |
| 2 | MAJOR | No nonlinear known answers | P14 added; power there stated as unvalidated |
| 3 | MAJOR | IDENT↔JOINT changes were not counted | Label changes reported for all rules |
| 4 | MAJOR | The rejected screened rule would have passed T1 and T2 | Screened rule is now the comparator; T2 is an absolute and relative share |
| 5 | MAJOR | Sentinel redraws barely perturb f | Part R resplits, now the main stability test |
| 6 | MAJOR | N1 is weak; no joint control in E0b data | N2 joint controls (0.90, 0.70) |
| 7 | MINOR | J3 omitted changed truths | Listed in §1.4; B2 a added |
| 8, 9 | MINOR | Problem cache and source changes not protected | Cache hashed and written atomically; parts stamped with the freeze file's hash |
| 10 | MINOR | Stored marginals not re-checked | About 18 jobs recompute them |
| 11 | MINOR | Lost certificates not reported | Reported in Parts S and E |
| 12 | MINOR | Wording | §1.2, §1.5 and §1.6 rewritten |

**Re-check of the redesign (same reviewer, 2026-12-25):** no blocker; ready to freeze after two small fixes. Handled: separate answers and causes in Part E (major, reporting only); P13 and P14 development runs disclosed (§1.6); same-label T2 share reported; the meaning of ADOPT stated (§1.4); docstrings, a toy test of the stability counts, and a stale cache removed.

### 1.9 Freeze
Frozen 2026-12-25 14:04. PREREG §1 SHA-256 `298408159e4e0e47…`; 62 files hashed in `reports/p0/_work/full_cond_freeze.txt`. Every part file is stamped with that freeze file's hash.

**Process deviation (logged 2026-12-25, before any result was read):** the project rule asks for `/code-review` on code changes. It was started about 7 minutes *after* the freeze, while parts S and K were already running. If it finds a defect that affects results, the affected parts will be fixed, re-frozen and re-run, and this will be logged here. No criterion will change.

**Code review outcome (2026-12-25):** 9 findings; 7 concern the separate new-probe study (E0c-N). Two concern this script, and neither is a defect in the scoring: (a) cached known-answer truths are not checked against the current source; (b) importing the script redirects the test suite to the study's cache. For this run, the P1-P12 source files are older than their caches, and the reviewer found the cached P13/P14 truths equal to a fresh build; only a docstring in `validation_full.py` changed afterwards. Both will be fixed after the run, because editing a frozen file mid-run would break the freeze. The truths will be rebuilt and compared before results are reported.

**Known-answer check (2026-12-25, before any result was read):** all 15 problems (P1-P14, with P3 as P3a and P3b) were rebuilt from the current source and are exactly equal to the cached copies used in the run. The stale-cache weakness therefore did not affect this study.

## 2. Results (run 2026-12-25; reviewed, see §2.6)
Source: `full_cond_results.json`, made by `p0_full_cond.py analyse`. The freeze check passed before scoring. Items marked *post hoc* were added after the results were seen; they are descriptive.

### 2.1 Outcome: **ADOPT** (all 8 criteria passed)
**What ADOPT means (§1.4):** from the next study on, each property is reported with a marginal verdict *and* whether a joint certificate is shown. No frozen outcome changes. How a joint certificate counts in HP0-2 (b) or in benchmark labels is an **open owner decision** (D-156).

| | Result | Pass |
|---|---|---|
| J1 | No scored variable's mean guess exceeds its limit; largest excess over the truth +0.006 (P12 C5 b). P8 log m is not scored (exact conditional not computed) | ✓ |
| J2 | 0 wrong answers. 0 false certificates in 340 chances; 227 joint certificates issued, all where the truth is ≥ 0.75 | ✓ |
| J3 | 10/10 for every listed variable | ✓ |
| J4 | Round-3 C1 and C2 pass on the marginal verdicts (0 wrong of 361 definite) | ✓ |
| T1 | 14 flips, against 18 screened (known before the freeze) and 34 D-151 | ✓ |
| T2 | 111 of 115 held in all three resplits (96.5%), against 95.9% screened and 91.3% D-151 | ✓ |
| N1 | Largest null estimate 0.060 (120 tests) | ✓ |
| N2 | The 0.90 control certified in 60/60 fits, the 0.70 control in 0/60 | ✓ |

**Limits of J2:** no known answer has a truth between about 0.72 and 0.75, so false certification is untested just below the bar. The hard cases (90 replicate-variables, truth 0.67-0.72) are essentially linear; only one nonlinear variable has a truth below the bar (P14 log μ_T, 0.468).

### 2.2 Stability: the passes are real, the lead over other rules is mostly not resolved
| | D-151 | Screened | This rule |
|---|---|---|---|
| Part S (1,920 variable-fits): certificates (joint) | 1,051 (172) | 1,136 (257) | 1,353 (474) |
| Part S: flips / label changes | 34 / 38 | 18 / 24 | 14 / 30 |
| Part R (480 variable-fits): certificates (joint) | 266 (45) | 289 (68) | 339 (118) |
| Part R: flips / label changes | 16 / 18 | 8 / 11 | 8 / 16 |
| Part R: held in all three (T2) | 84/92, 91.3% | 94/98, 95.9% | 111/115, 96.5% |
| Part R: held with the same label | 83/92, 90.2% | 93/98, 94.9% | 107/115, 93.0% |

- **T2's lead over the screened rule is a larger denominator,** not fewer failures: each rule has 4 unstable variable-fits. With the same label required, the lead reverses and T2's relative part would fail. T1 would fail too if label changes were counted instead of flips (30 against 24).
- **Uncertainty (*post hoc*, bootstrap over fits, 95%), this rule minus the other, in points:** Part R share held: −1.6 to +12.5 against D-151, −4.7 to +6.7 against screened. Part S share held: +0.6 to +6.0 against D-151, −1.1 to +2.9 against screened. This rule's own T2 share: 93.1-99.2%; with the same label 88.5-97.1%, which includes values below 90%.
- **Most certificates in T2 are "identifiable", which is the same under all three rules.** For the joint certificate itself (*post hoc*; variable-fits labelled joint in at least one run):

| | D-151 | Screened | This rule |
|---|---|---|---|
| Part R: certified in all three | 12/17 | 22/24 | 39/43 (91%) |
| Part R: joint in all three | 11/17 | 21/24 | 35/43 (81%) |
| Part S: certified in all three | 52/63 | 85/89 | 159/166 |
| Part S: joint in all three | 50/63 | 82/89 | 151/166 |

- So about **1 in 5** joint labels seen in any resplit is not joint in all three.
- **Reading:** sentinel redraws favour this rule over D-151. In the resplits, the differences from both other rules are within sampling uncertainty.
- No D-151 joint certificate was lost in Part S. The 18 marginal re-checks matched exactly.

### 2.3 Power near the bar and for nonlinear problems (not criteria)
| Variable | Exact | Mean guess | Certified |
|---|---|---|---|
| P12 C5 a | 0.805 | | 10/10 |
| P12 C2 a | 0.776 | | 4/10 |
| P7 log b | 0.769 | | 2/10 |
| P8 log μ_T | 0.801 | 0.728 | **0/10** |
| P14 log m | 0.950 | | 10/10 |
| P14 log μ_s | 0.870 | 0.789 | 9/10 |
| P14 a | 0.884 | 0.786 | 5/10 |
| P14 b | 0.884 | 0.801 | 7/10 |

Apart from P12 C5 a and P14 log m, the rule **misses some real joint structure** here. "Not shown" must not be read as "not joint".

### 2.4 Effect on earlier studies (Part E, descriptive; frozen outcomes are unchanged)
| Study | Cells | Joint, D-151 → this rule | Gained from inconclusive / partial / not identifiable |
|---|---|---|---|
| E0b v2 | 2,340 | 21 → 155 | 90 / 33 / 11 |
| M12 | 173 | 4 → 17 | 7 / 6 / 0 |
| E0b-T | 1,920 | 57 → 157 | 71 / 24 / 5 |

- One further E0b v2 cell changed only because the judges' guard was removed. Cells that lost the guard and also gained a certificate are counted as gained.
- No cell lost a D-151 joint label, and no "identifiable" count changed.
- The summary label hides the marginal verdict; `full_cond_results.json` stores both for every cell, and both must be shown when cells are quoted (§1.2).
- Most gains (207 of 247) are μ_s, m, τ and ζ. They mean "known once **every** other property is known", a **weaker claim** than D-151's joint. They are not new properties identified from the data alone, and not progress on HP0-2.

### 2.5 Predictions against results
All criteria predicted to pass did (J1, J2, J4, N1, N2; J3 at 85%, T1 at 75%). T2 (55%) and ADOPT (45%) also happened. P8 log μ_T was never certified, as predicted. Joint certificates rose 7.4×, 4.3× and 2.8× ("several-fold" predicted).

### 2.6 Independent results review (`CLAUDE.md` checkpoint 2), 2026-12-25 (review 23)
A fresh subagent that saw only the files recomputed J1-J3, T1, T2, N1, N2 and the Part E joint counts from the raw parts, and re-derived the known-answer marginal verdicts (0 wrong in 760). All matched, and the freeze is intact. Verdict on the draft: not ready until the text was fixed; nothing to re-run. All 11 findings accepted:

| # | Severity | Finding | Handling |
|---|---|---|---|
| 1 | MAJOR | "More stable than D-151" overclaimed; no uncertainty | Reworded, intervals added (§2.2) |
| 2 | MAJOR | T2 is dominated by "identifiable" certificates | Joint-only table added (§2.2) |
| 3 | MAJOR | Wrong explanation of T2's lead | Corrected (§2.2) |
| 4 | MAJOR | Items required by §1.4 missing | Table added (§2.2) |
| 5 | MAJOR | Meaning of ADOPT not stated | §2.1 |
| 6 | MINOR | J2 count wrong (380) | 340, with limits (§2.1) |
| 7-10 | MINOR | J1 exclusion, shortfalls, Part E wording, predictions | §2.1, §2.3-2.5 |
| 11 | MINOR | This section was missing | Added |

The review did not refit any guess or judge, rebuild the exact truths, or recompute the D-151 baseline labels.

**Open:** the two cache weaknesses from the code review (§1.9) are still in `p0_full_cond.py`. The script is kept exactly as frozen until this study is committed, so that the scoring can be reproduced.
