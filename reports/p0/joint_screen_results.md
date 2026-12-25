# E0c-0: screened joint rule (cluster at |residual corr| > 0.6), results

> **Scope (S4).** These results describe what is identifiable **in principle**, in the simulator, from the stated summaries and noise model. They are not evidence that any learned model will learn them.

Generated 2026-12-21 14:34 (re-analysis of the 14:28 run, deviation 2). Pre-registration `joint_screen.md` §1 (SHA-256 `22a96231ed1f46a0…`).

## Outcome: **DO NOT ADOPT**

| Check | Result | Pass |
|---|---|---|
| Integrity: Part K guesses at 0.8 = stored | 0 mismatches | True |
| Integrity: Part S guesses at 0.8 = stored (orig, g3) | 0 mismatches | True |
| Integrity: Part E guesses at 0.8 = frozen (v2, M12) | 0 mismatches | True |
| Integrity: F-48 reproduced (D-151, default, orig vs g3) | {'cluster gone': 7, 'cluster new': 2, 'IDENT bar': 4} | True |
| J1 validity | 24/24 | True |
| J2 no wrong definite verdict | 0 wrong | True |
| J3 power (≥ 9/10 each) | {'P2 log m': 10, 'P2 log μ': 10, 'P10 B1 a': 10, 'P10 B2 a': 10, 'P10 B4 a': 10, 'P12 C1 a': 10, 'P10 B1 b': 10, 'P10 B2 b': 10, 'P10 B3 b': 10, 'P11 log a': 10} | True |
| J4 round-3 C1 and C2 | C1 True, C2 True | True |
| S1 cluster-caused flips (robust, screened) ≤ 3 and ≤ D-151 | 6 vs 22 | False |
| S2 JOINT-related flips, screened ≤ D-151 (robust) | 8 vs 22 | True |
| S3 knife-edge partner correlations (±0.05), 0.6 < 0.8 | {'0.5': 134, '0.6': 52, '0.8': 143} | True |

## Part S: flips by setting, rule, draw pair and cause

- **default D-151:** {'g3-g4 | IDENT bar': 6, 'g3-g4 | cluster': 9, 'orig-g3 | IDENT bar': 4, 'orig-g3 | cluster': 9, 'orig-g4 | IDENT bar': 2, 'orig-g4 | cluster': 4}
- **default screen:** {'g3-g4 | IDENT bar': 5, 'g3-g4 | cluster': 3, 'orig-g3 | IDENT bar': 3, 'orig-g3 | cluster': 1, 'orig-g3 | cond bar': 1, 'orig-g4 | IDENT bar': 2, 'orig-g4 | cluster': 2, 'orig-g4 | cond bar': 1}
- **robust D-151:** {'g3-g4 | IDENT bar': 6, 'g3-g4 | cluster': 9, 'orig-g3 | IDENT bar': 4, 'orig-g3 | cluster': 9, 'orig-g4 | IDENT bar': 2, 'orig-g4 | cluster': 4}
- **robust screen:** {'g3-g4 | IDENT bar': 5, 'g3-g4 | cluster': 3, 'orig-g3 | IDENT bar': 3, 'orig-g3 | cluster': 1, 'orig-g3 | cond bar': 1, 'orig-g4 | IDENT bar': 2, 'orig-g4 | cluster': 2, 'orig-g4 | cond bar': 1}

Cluster-caused: {'default D-151': 22, 'default screen': 6, 'robust D-151': 22, 'robust screen': 6}. JOINT-related: {'default D-151': 22, 'default screen': 8, 'robust D-151': 22, 'robust screen': 8}. JOINT certificates (variable-fit-draws): {'default D-151': 172, 'default screen': 257, 'robust D-151': 172, 'robust screen': 257}. Robust fits failing the gate in any draw: 0. Unique unstable variable-fits: {'default D-151': 17, 'default screen': 9, 'robust D-151': 17, 'robust screen': 9}. IDENT-bar flips with a cluster difference: {'default D-151': 0, 'default screen': 0, 'robust D-151': 0, 'robust screen': 0}. Flips after the gate demotes failing fits (production): {'default D-151': 66, 'default screen': 54, 'robust D-151': 34, 'robust screen': 18}. Guard-band flag flips (marginal ↔ inconclusive): {'robust, 3 draw pairs': 14}.

| Residual abs. corr between real variables (robust, all draws) | count |
|---|---|
| 0.00–0.30 | 19619 |
| 0.30–0.40 | 234 |
| 0.40–0.50 | 159 |
| 0.50–0.55 | 73 |
| 0.55–0.60 | 36 |
| 0.60–0.65 | 15 |
| 0.65–0.70 | 22 |
| 0.70–0.75 | 33 |
| 0.75–0.80 | 39 |
| 0.80–0.85 | 102 |
| 0.85–0.90 | 52 |
| 0.90–1.00 | 16 |

### Flips

| Setting | Rule | Draws | Cond | Fit | Variable | Cause | cert | g lower | partner corr | pair lower | cond lower |
|---|---|---|---|---|---|---|---|---|---|---|---|
| default | D-151 | orig-g3 | T0 | A|K|box|push|F|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.463, 0.442) | {'log_m': (-0.818, -0.797)} | (0.941, –) | (0.896, –) |
| default | D-151 | g3-g4 | T0 | A|K|box|push|F|expected|primary| | log_mu_s | cluster | ('', 'JOINT') | (0.442, 0.448) | {'log_m': (-0.797, -0.808)} | (–, 0.933) | (–, 0.895) |
| default | D-151 | orig-g3 | T0 | P|K|box|lift+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.488, 0.500) | {'log_tau': (-0.691, -0.843)} | (–, 0.977) | (–, 0.969) |
| default | D-151 | orig-g4 | T0 | P|K|box|lift+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.488, 0.498) | {'log_tau': (-0.691, -0.841)} | (–, 0.975) | (–, 0.970) |
| default | D-151 | orig-g4 | T0 | P|K|sphere|strike+lift|F|expected|primary| | log_tau | IDENT bar | ('IDENT', '') | (0.751, 0.745) | {} | (–, –) | (–, –) |
| default | D-151 | g3-g4 | T0 | P|K|sphere|strike+lift|F|expected|primary| | log_tau | IDENT bar | ('IDENT', '') | (0.752, 0.745) | {} | (–, –) | (–, –) |
| default | D-151 | orig-g3 | T0n | A|K|cylinder|strike|F|expected|primary| | log_mu_s | IDENT bar | ('IDENT', '') | (0.756, 0.748) | {} | (–, –) | (–, –) |
| default | D-151 | g3-g4 | T0n | A|K|cylinder|strike|F|expected|primary| | log_mu_s | IDENT bar | ('', 'IDENT') | (0.748, 0.756) | {} | (–, –) | (–, –) |
| default | D-151 | orig-g4 | T0n | P|K|box|drop+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.521, 0.523) | {'log_tau': (-0.724, -0.816)} | (–, 0.976) | (–, 0.968) |
| default | D-151 | g3-g4 | T0n | P|K|box|drop+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.515, 0.523) | {'log_tau': (-0.726, -0.816)} | (–, 0.976) | (–, 0.968) |
| default | D-151 | orig-g3 | T0n | P|K|box|push+press|F|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.474, 0.473) | {'log_m': (-0.804, -0.791)} | (0.928, –) | (0.869, –) |
| default | D-151 | g3-g4 | T0n | P|K|box|push+press|F|expected|primary| | log_mu_s | cluster | ('', 'JOINT') | (0.473, 0.486) | {'log_m': (-0.791, -0.805)} | (–, 0.930) | (–, 0.872) |
| default | D-151 | orig-g3 | T0n | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('IDENT', '') | (0.756, 0.748) | {} | (–, –) | (–, –) |
| default | D-151 | g3-g4 | T0n | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.748, 0.761) | {} | (–, –) | (–, –) |
| default | D-151 | orig-g3 | T0n | P|K|box|strike+press|F|expected|primary| | zeta | cluster | ('JOINT', '') | (0.469, 0.490) | {'log_tau': (-0.881, -0.764)} | (0.979, –) | (0.901, –) |
| default | D-151 | g3-g4 | T0n | P|K|box|strike+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.490, 0.470) | {'log_tau': (-0.764, -0.881)} | (–, 0.979) | (–, 0.907) |
| default | D-151 | orig-g3 | T1 | P|K|box|drop+press|F|expected|primary| | zeta | cluster | ('JOINT', '') | (0.518, 0.511) | {'log_tau': (-0.803, -0.78)} | (0.975, –) | (0.973, –) |
| default | D-151 | g3-g4 | T1 | P|K|box|drop+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.511, 0.515) | {'log_tau': (-0.78, -0.817)} | (–, 0.976) | (–, 0.975) |
| default | D-151 | orig-g3 | T1 | P|K|box|push+press|F|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.482, 0.489) | {'log_m': (-0.809, -0.791)} | (0.930, –) | (0.873, –) |
| default | D-151 | g3-g4 | T1 | P|K|box|push+press|F|expected|primary| | log_mu_s | cluster | ('', 'JOINT') | (0.489, 0.488) | {'log_m': (-0.791, -0.81)} | (–, 0.932) | (–, 0.871) |
| default | D-151 | orig-g3 | T1 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('IDENT', '') | (0.756, 0.746) | {} | (–, –) | (–, –) |
| default | D-151 | g3-g4 | T1 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.746, 0.761) | {} | (–, –) | (–, –) |
| default | D-151 | orig-g3 | T1 | P|K|sphere|strike+drop|F|expected|primary| | log_tau | IDENT bar | ('IDENT', '') | (0.752, 0.749) | {} | (–, –) | (–, –) |
| default | D-151 | g3-g4 | T1 | P|K|sphere|strike+drop|F|expected|primary| | log_tau | IDENT bar | ('', 'IDENT') | (0.749, 0.752) | {} | (–, –) | (–, –) |
| default | D-151 | orig-g3 | T2 | P|K|box|push+press|F|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.479, 0.484) | {'log_m': (-0.809, -0.788)} | (0.930, –) | (0.872, –) |
| default | D-151 | g3-g4 | T2 | P|K|box|push+press|F|expected|primary| | log_mu_s | cluster | ('', 'JOINT') | (0.484, 0.482) | {'log_m': (-0.788, -0.804)} | (–, 0.930) | (–, 0.870) |
| default | D-151 | orig-g3 | T2 | P|K|box|push+press|F|expected|primary| | zeta | cluster | ('JOINT', '') | (0.476, 0.477) | {'log_tau': (-0.805, -0.79)} | (0.964, –) | (0.868, –) |
| default | D-151 | g3-g4 | T2 | P|K|box|push+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.477, 0.485) | {'log_tau': (-0.79, -0.81)} | (–, 0.965) | (–, 0.863) |
| default | D-151 | orig-g4 | T2 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.748, 0.758) | {} | (–, –) | (–, –) |
| default | D-151 | g3-g4 | T2 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.745, 0.758) | {} | (–, –) | (–, –) |
| default | D-151 | orig-g4 | T2 | P|K|box|strike+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.484, 0.478) | {'log_tau': (-0.75, -0.817)} | (–, 0.965) | (–, 0.877) |
| default | D-151 | g3-g4 | T2 | P|K|box|strike+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.476, 0.478) | {'log_tau': (-0.766, -0.817)} | (–, 0.965) | (–, 0.877) |
| default | D-151 | orig-g3 | T2 | P|K|sphere|push+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.434, 0.421) | {'log_tau': (-0.798, -0.816)} | (–, 0.968) | (–, 0.871) |
| default | D-151 | orig-g4 | T2 | P|K|sphere|push+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.434, 0.435) | {'log_tau': (-0.798, -0.803)} | (–, 0.970) | (–, 0.872) |
| default | screen | orig-g4 | T0 | P|K|sphere|strike+lift|F|expected|primary| | log_tau | IDENT bar | ('IDENT', '') | (0.751, 0.745) | {} | (–, –) | (–, –) |
| default | screen | g3-g4 | T0 | P|K|sphere|strike+lift|F|expected|primary| | log_tau | IDENT bar | ('IDENT', '') | (0.752, 0.745) | {} | (–, –) | (–, –) |
| default | screen | orig-g3 | T0n | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('IDENT', '') | (0.756, 0.748) | {} | (–, –) | (–, –) |
| default | screen | g3-g4 | T0n | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.748, 0.761) | {} | (–, –) | (–, –) |
| default | screen | orig-g3 | T1 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('IDENT', '') | (0.756, 0.746) | {} | (–, –) | (–, –) |
| default | screen | g3-g4 | T1 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.746, 0.761) | {} | (–, –) | (–, –) |
| default | screen | orig-g3 | T1 | P|K|sphere|strike+drop|F|expected|primary| | log_tau | IDENT bar | ('IDENT', '') | (0.752, 0.749) | {} | (–, –) | (–, –) |
| default | screen | g3-g4 | T1 | P|K|sphere|strike+drop|F|expected|primary| | log_tau | IDENT bar | ('', 'IDENT') | (0.749, 0.752) | {} | (–, –) | (–, –) |
| default | screen | orig-g4 | T2 | A|K|cylinder|strike|F|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.737, 0.731) | {'log_m': (-0.635, -0.597)} | (0.963, –) | (0.897, –) |
| default | screen | g3-g4 | T2 | A|K|cylinder|strike|F|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.738, 0.731) | {'log_m': (-0.649, -0.597)} | (0.963, –) | (0.896, –) |
| default | screen | orig-g4 | T2 | A|K|cylinder|strike|F|expected|primary| | log_tau | cluster | ('JOINT', '') | (0.577, 0.555) | {'log_m': (0.606, 0.565)} | (0.962, –) | (0.803, –) |
| default | screen | g3-g4 | T2 | A|K|cylinder|strike|F|expected|primary| | log_tau | cluster | ('JOINT', '') | (0.576, 0.555) | {'log_m': (0.619, 0.565)} | (0.962, –) | (0.798, –) |
| default | screen | orig-g3 | T2 | A|K|cylinder|strike|V|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.661, 0.666) | {'log_tau': (-0.608, -0.597)} | (0.828, –) | (0.807, –) |
| default | screen | g3-g4 | T2 | A|K|cylinder|strike|V|expected|primary| | log_mu_s | cluster | ('', 'JOINT') | (0.666, 0.657) | {'log_tau': (-0.597, -0.612)} | (–, 0.827) | (–, 0.822) |
| default | screen | orig-g3 | T2 | A|K|sphere|press|F|expected|primary| | log_m | cond bar | ('', 'JOINT') | (0.363, 0.359) | {'log_tau': (0.714, 0.715)} | (0.927, 0.929) | (0.750, 0.760) |
| default | screen | orig-g4 | T2 | A|K|sphere|press|F|expected|primary| | log_m | cond bar | ('', 'JOINT') | (0.363, 0.363) | {'log_tau': (0.714, 0.716)} | (0.927, 0.928) | (0.750, 0.760) |
| default | screen | orig-g4 | T2 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.748, 0.758) | {} | (–, –) | (–, –) |
| default | screen | g3-g4 | T2 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.745, 0.758) | {} | (–, –) | (–, –) |
| robust | D-151 | orig-g3 | T0 | A|K|box|push|F|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.463, 0.442) | {'log_m': (-0.818, -0.797)} | (0.941, –) | (0.896, –) |
| robust | D-151 | g3-g4 | T0 | A|K|box|push|F|expected|primary| | log_mu_s | cluster | ('', 'JOINT') | (0.442, 0.448) | {'log_m': (-0.797, -0.808)} | (–, 0.933) | (–, 0.895) |
| robust | D-151 | orig-g3 | T0 | P|K|box|lift+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.488, 0.500) | {'log_tau': (-0.692, -0.843)} | (–, 0.977) | (–, 0.969) |
| robust | D-151 | orig-g4 | T0 | P|K|box|lift+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.488, 0.498) | {'log_tau': (-0.692, -0.841)} | (–, 0.975) | (–, 0.970) |
| robust | D-151 | orig-g4 | T0 | P|K|sphere|strike+lift|F|expected|primary| | log_tau | IDENT bar | ('IDENT', '') | (0.751, 0.745) | {} | (–, –) | (–, –) |
| robust | D-151 | g3-g4 | T0 | P|K|sphere|strike+lift|F|expected|primary| | log_tau | IDENT bar | ('IDENT', '') | (0.752, 0.745) | {} | (–, –) | (–, –) |
| robust | D-151 | orig-g3 | T0n | A|K|cylinder|strike|F|expected|primary| | log_mu_s | IDENT bar | ('IDENT', '') | (0.756, 0.748) | {} | (–, –) | (–, –) |
| robust | D-151 | g3-g4 | T0n | A|K|cylinder|strike|F|expected|primary| | log_mu_s | IDENT bar | ('', 'IDENT') | (0.748, 0.756) | {} | (–, –) | (–, –) |
| robust | D-151 | orig-g4 | T0n | P|K|box|drop+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.522, 0.523) | {'log_tau': (-0.724, -0.816)} | (–, 0.976) | (–, 0.968) |
| robust | D-151 | g3-g4 | T0n | P|K|box|drop+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.516, 0.523) | {'log_tau': (-0.726, -0.816)} | (–, 0.976) | (–, 0.968) |
| robust | D-151 | orig-g3 | T0n | P|K|box|push+press|F|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.474, 0.473) | {'log_m': (-0.804, -0.791)} | (0.928, –) | (0.869, –) |
| robust | D-151 | g3-g4 | T0n | P|K|box|push+press|F|expected|primary| | log_mu_s | cluster | ('', 'JOINT') | (0.473, 0.486) | {'log_m': (-0.791, -0.804)} | (–, 0.930) | (–, 0.872) |
| robust | D-151 | orig-g3 | T0n | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('IDENT', '') | (0.756, 0.748) | {} | (–, –) | (–, –) |
| robust | D-151 | g3-g4 | T0n | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.748, 0.762) | {} | (–, –) | (–, –) |
| robust | D-151 | orig-g3 | T0n | P|K|box|strike+press|F|expected|primary| | zeta | cluster | ('JOINT', '') | (0.470, 0.490) | {'log_tau': (-0.881, -0.764)} | (0.979, –) | (0.901, –) |
| robust | D-151 | g3-g4 | T0n | P|K|box|strike+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.490, 0.470) | {'log_tau': (-0.764, -0.881)} | (–, 0.979) | (–, 0.907) |
| robust | D-151 | orig-g3 | T1 | P|K|box|drop+press|F|expected|primary| | zeta | cluster | ('JOINT', '') | (0.518, 0.511) | {'log_tau': (-0.803, -0.78)} | (0.976, –) | (0.973, –) |
| robust | D-151 | g3-g4 | T1 | P|K|box|drop+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.511, 0.515) | {'log_tau': (-0.78, -0.818)} | (–, 0.976) | (–, 0.975) |
| robust | D-151 | orig-g3 | T1 | P|K|box|push+press|F|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.482, 0.489) | {'log_m': (-0.809, -0.791)} | (0.930, –) | (0.873, –) |
| robust | D-151 | g3-g4 | T1 | P|K|box|push+press|F|expected|primary| | log_mu_s | cluster | ('', 'JOINT') | (0.489, 0.488) | {'log_m': (-0.791, -0.81)} | (–, 0.933) | (–, 0.871) |
| robust | D-151 | orig-g3 | T1 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('IDENT', '') | (0.756, 0.746) | {} | (–, –) | (–, –) |
| robust | D-151 | g3-g4 | T1 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.746, 0.761) | {} | (–, –) | (–, –) |
| robust | D-151 | orig-g3 | T1 | P|K|sphere|strike+drop|F|expected|primary| | log_tau | IDENT bar | ('IDENT', '') | (0.752, 0.749) | {} | (–, –) | (–, –) |
| robust | D-151 | g3-g4 | T1 | P|K|sphere|strike+drop|F|expected|primary| | log_tau | IDENT bar | ('', 'IDENT') | (0.749, 0.752) | {} | (–, –) | (–, –) |
| robust | D-151 | orig-g3 | T2 | P|K|box|push+press|F|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.479, 0.484) | {'log_m': (-0.809, -0.788)} | (0.930, –) | (0.872, –) |
| robust | D-151 | g3-g4 | T2 | P|K|box|push+press|F|expected|primary| | log_mu_s | cluster | ('', 'JOINT') | (0.484, 0.482) | {'log_m': (-0.788, -0.804)} | (–, 0.930) | (–, 0.870) |
| robust | D-151 | orig-g3 | T2 | P|K|box|push+press|F|expected|primary| | zeta | cluster | ('JOINT', '') | (0.476, 0.477) | {'log_tau': (-0.805, -0.79)} | (0.964, –) | (0.868, –) |
| robust | D-151 | g3-g4 | T2 | P|K|box|push+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.477, 0.485) | {'log_tau': (-0.79, -0.81)} | (–, 0.965) | (–, 0.863) |
| robust | D-151 | orig-g4 | T2 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.748, 0.758) | {} | (–, –) | (–, –) |
| robust | D-151 | g3-g4 | T2 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.745, 0.758) | {} | (–, –) | (–, –) |
| robust | D-151 | orig-g4 | T2 | P|K|box|strike+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.484, 0.478) | {'log_tau': (-0.751, -0.817)} | (–, 0.965) | (–, 0.877) |
| robust | D-151 | g3-g4 | T2 | P|K|box|strike+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.476, 0.478) | {'log_tau': (-0.766, -0.817)} | (–, 0.965) | (–, 0.877) |
| robust | D-151 | orig-g3 | T2 | P|K|sphere|push+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.434, 0.421) | {'log_tau': (-0.799, -0.816)} | (–, 0.968) | (–, 0.871) |
| robust | D-151 | orig-g4 | T2 | P|K|sphere|push+press|F|expected|primary| | zeta | cluster | ('', 'JOINT') | (0.434, 0.435) | {'log_tau': (-0.799, -0.803)} | (–, 0.970) | (–, 0.872) |
| robust | screen | orig-g4 | T0 | P|K|sphere|strike+lift|F|expected|primary| | log_tau | IDENT bar | ('IDENT', '') | (0.751, 0.745) | {} | (–, –) | (–, –) |
| robust | screen | g3-g4 | T0 | P|K|sphere|strike+lift|F|expected|primary| | log_tau | IDENT bar | ('IDENT', '') | (0.752, 0.745) | {} | (–, –) | (–, –) |
| robust | screen | orig-g3 | T0n | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('IDENT', '') | (0.756, 0.748) | {} | (–, –) | (–, –) |
| robust | screen | g3-g4 | T0n | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.748, 0.762) | {} | (–, –) | (–, –) |
| robust | screen | orig-g3 | T1 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('IDENT', '') | (0.756, 0.746) | {} | (–, –) | (–, –) |
| robust | screen | g3-g4 | T1 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.746, 0.761) | {} | (–, –) | (–, –) |
| robust | screen | orig-g3 | T1 | P|K|sphere|strike+drop|F|expected|primary| | log_tau | IDENT bar | ('IDENT', '') | (0.752, 0.749) | {} | (–, –) | (–, –) |
| robust | screen | g3-g4 | T1 | P|K|sphere|strike+drop|F|expected|primary| | log_tau | IDENT bar | ('', 'IDENT') | (0.749, 0.752) | {} | (–, –) | (–, –) |
| robust | screen | orig-g4 | T2 | A|K|cylinder|strike|F|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.737, 0.731) | {'log_m': (-0.635, -0.597)} | (0.963, –) | (0.897, –) |
| robust | screen | g3-g4 | T2 | A|K|cylinder|strike|F|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.738, 0.731) | {'log_m': (-0.649, -0.597)} | (0.963, –) | (0.896, –) |
| robust | screen | orig-g4 | T2 | A|K|cylinder|strike|F|expected|primary| | log_tau | cluster | ('JOINT', '') | (0.577, 0.555) | {'log_m': (0.605, 0.565)} | (0.962, –) | (0.803, –) |
| robust | screen | g3-g4 | T2 | A|K|cylinder|strike|F|expected|primary| | log_tau | cluster | ('JOINT', '') | (0.576, 0.555) | {'log_m': (0.619, 0.565)} | (0.962, –) | (0.798, –) |
| robust | screen | orig-g3 | T2 | A|K|cylinder|strike|V|expected|primary| | log_mu_s | cluster | ('JOINT', '') | (0.661, 0.666) | {'log_tau': (-0.608, -0.597)} | (0.828, –) | (0.807, –) |
| robust | screen | g3-g4 | T2 | A|K|cylinder|strike|V|expected|primary| | log_mu_s | cluster | ('', 'JOINT') | (0.666, 0.657) | {'log_tau': (-0.597, -0.612)} | (–, 0.827) | (–, 0.822) |
| robust | screen | orig-g3 | T2 | A|K|sphere|press|F|expected|primary| | log_m | cond bar | ('', 'JOINT') | (0.363, 0.359) | {'log_tau': (0.713, 0.711)} | (0.927, 0.929) | (0.750, 0.760) |
| robust | screen | orig-g4 | T2 | A|K|sphere|press|F|expected|primary| | log_m | cond bar | ('', 'JOINT') | (0.363, 0.363) | {'log_tau': (0.713, 0.713)} | (0.927, 0.928) | (0.750, 0.760) |
| robust | screen | orig-g4 | T2 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.748, 0.758) | {} | (–, –) | (–, –) |
| robust | screen | g3-g4 | T2 | P|K|box|strike+press|F|expected|primary| | log_m | IDENT bar | ('', 'IDENT') | (0.745, 0.758) | {} | (–, –) | (–, –) |

## Part K: conditional guess validity (exact partners)

| Problem | Variable | exact c(j given partners) | mean ± sd | lower ≤ truth + 0.01 (/10) | J1 |
|---|---|---|---|---|---|
| P2 | log m | 0.997 | 0.997 ± 0.000 | 10 | True |
| P2 | log μ | 0.997 | 0.997 ± 0.000 | 10 | True |
| P7 | log a (wide) | 0.995 | 0.994 ± 0.000 | 10 | True |
| P7 | log b (narrow) | 0.769 | 0.754 ± 0.015 | 10 | True |
| P10 | B1 knife-edge: a | 0.900 | 0.900 ± 0.006 | 10 | True |
| P10 | B1 knife-edge: b | 0.989 | 0.989 ± 0.001 | 10 | True |
| P10 | B2 low loading: a | 0.900 | 0.896 ± 0.004 | 10 | True |
| P10 | B2 low loading: b | 0.997 | 0.997 ± 0.000 | 10 | True |
| P10 | B3 cond 0.70: a | 0.700 | 0.693 ± 0.018 | 10 | True |
| P10 | B3 cond 0.70: b | 0.950 | 0.949 ± 0.002 | 10 | True |
| P10 | B4 corr 0.80: a | 0.900 | 0.900 ± 0.005 | 10 | True |
| P10 | B4 corr 0.80: b | 0.711 | 0.707 ± 0.015 | 10 | True |
| P11 | log a (wide) | 0.992 | 0.992 ± 0.000 | 10 | True |
| P11 | log b (narrow) | 0.696 | 0.684 ± 0.012 | 10 | True |
| P12 | C1 mid corr joint: a | 0.822 | 0.820 ± 0.009 | 10 | True |
| P12 | C1 mid corr joint: b | 0.596 | 0.588 ± 0.015 | 10 | True |
| P12 | C2 at screen: a | 0.776 | 0.772 ± 0.015 | 10 | True |
| P12 | C2 at screen: b | 0.464 | 0.467 ± 0.026 | 9 | True |
| P12 | C3 mid corr cond 0.70: a | 0.700 | 0.698 ± 0.012 | 10 | True |
| P12 | C3 mid corr cond 0.70: b | 0.700 | 0.706 ± 0.012 | 10 | True |
| P12 | C4 above screen: a | 0.835 | 0.831 ± 0.006 | 10 | True |
| P12 | C4 above screen: b | 0.491 | 0.491 ± 0.017 | 10 | True |
| P12 | C5 below screen: a | 0.805 | 0.805 ± 0.009 | 10 | True |
| P12 | C5 below screen: b | 0.376 | 0.384 ± 0.032 | 10 | True |

## Part K: verdicts (screened vs D-151)

| Problem | Variable | known (screened / D-151) | screened | D-151 | wrong (screened / D-151) | cluster formed (0.6 / 0.8) | guard band |
|---|---|---|---|---|---|---|---|
| P2 | log m | joint only / joint only | {'joint only': 10} | {'joint only': 10} | 0 / 0 | 10 / 10 | 0/10 |
| P2 | log μ | joint only / joint only | {'joint only': 10} | {'joint only': 10} | 0 / 0 | 10 / 10 | 0/10 |
| P7 | log a (wide) | identifiable / identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 / 0 | 10 / 10 | 0/10 |
| P7 | log b (narrow) | joint only / joint only | {'inconclusive': 8, 'joint only': 2} | {'inconclusive': 8, 'joint only': 2} | 0 / 0 | 10 / 10 | 0/10 |
| P8 | log m | identifiable / identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 / 0 | 7 / 0 | 3/10 |
| P8 | log μ_s | identifiable / identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 / 0 | 7 / 0 | 3/10 |
| P8 | log μ_T (narrow) | not identifiable / not identifiable | {'not identifiable': 9, 'inconclusive': 1} | {'not identifiable': 9, 'inconclusive': 1} | 0 / 0 | 0 / 0 | 0/10 |
| P8 | p (masked by abort) | partial / partial | {'partial': 10} | {'partial': 10} | 0 / 0 | 0 / 0 | 0/10 |
| P8 | r (stress, c≈0.67) | partial / partial | {'partial': 10} | {'partial': 10} | 0 / 0 | 0 / 0 | 0/10 |
| P8 | u null0 | not identifiable / not identifiable | {'not identifiable': 9, 'inconclusive': 1} | {'not identifiable': 9, 'inconclusive': 1} | 0 / 0 | 0 / 0 | 0/10 |
| P8 | u null1 | not identifiable / not identifiable | {'not identifiable': 9, 'inconclusive': 1} | {'not identifiable': 9, 'inconclusive': 1} | 0 / 0 | 0 / 0 | 0/10 |
| P8 | u null2 | not identifiable / not identifiable | {'not identifiable': 10} | {'not identifiable': 10} | 0 / 0 | 0 / 0 | 0/10 |
| P8 | u null3 | not identifiable / not identifiable | {'not identifiable': 9, 'inconclusive': 1} | {'not identifiable': 9, 'inconclusive': 1} | 0 / 0 | 0 / 0 | 0/10 |
| P8 | u null4 | not identifiable / not identifiable | {'not identifiable': 10} | {'not identifiable': 10} | 0 / 0 | 0 / 0 | 0/10 |
| P8 | u null5 | not identifiable / not identifiable | {'not identifiable': 8, 'inconclusive': 2} | {'not identifiable': 8, 'inconclusive': 2} | 0 / 0 | 0 / 0 | 0/10 |
| P8 | g null | not identifiable / not identifiable | {'not identifiable': 10} | {'not identifiable': 10} | 0 / 0 | 0 / 0 | 0/10 |
| P10 | B1 knife-edge: a | joint only / joint only | {'joint only': 10} | {'joint only': 10} | 0 / 0 | 10 / 10 | 0/10 |
| P10 | B1 knife-edge: b | identifiable / identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 / 0 | 10 / 10 | 0/10 |
| P10 | B2 low loading: a | joint only / joint only | {'joint only': 10} | {'joint only': 10} | 0 / 0 | 10 / 10 | 0/10 |
| P10 | B2 low loading: b | identifiable / identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 / 0 | 10 / 10 | 0/10 |
| P10 | B3 cond 0.70: a | not identifiable / not identifiable | {'inconclusive': 10} | {'inconclusive': 10} | 0 / 0 | 10 / 9 | 0/10 |
| P10 | B3 cond 0.70: b | identifiable / identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 / 0 | 10 / 9 | 0/10 |
| P10 | B4 corr 0.80: a | joint only / joint only/partial | {'joint only': 10} | {'joint only': 6, 'inconclusive': 4} | 0 / 0 | 10 / 6 | 0/10 |
| P10 | B4 corr 0.80: b | not identifiable / not identifiable | {'inconclusive': 10} | {'inconclusive': 10} | 0 / 0 | 10 / 6 | 0/10 |
| P11 | log a (wide) | identifiable / identifiable | {'identifiable': 10} | {'identifiable': 10} | 0 / 0 | 10 / 9 | 0/10 |
| P11 | log b (narrow) | not identifiable / not identifiable | {'inconclusive': 10} | {'inconclusive': 10} | 0 / 0 | 10 / 9 | 0/10 |
| P12 | C1 mid corr joint: a | joint only / partial | {'joint only': 10} | {'partial': 10} | 0 / 0 | 10 / 0 | 0/10 |
| P12 | C1 mid corr joint: b | not identifiable / not identifiable | {'inconclusive': 10} | {'inconclusive': 9, 'not identifiable': 1} | 0 / 0 | 10 / 0 | 0/10 |
| P12 | C2 at screen: a | partial/joint only / partial | {'inconclusive': 7, 'joint only': 3} | {'partial': 10} | 0 / 0 | 8 / 0 | 2/10 |
| P12 | C2 at screen: b | not identifiable / not identifiable | {'inconclusive': 10} | {'not identifiable': 7, 'inconclusive': 3} | 0 / 0 | 8 / 0 | 2/10 |
| P12 | C3 mid corr cond 0.70: a | partial / partial | {'inconclusive': 10} | {'partial': 10} | 0 / 0 | 10 / 0 | 0/10 |
| P12 | C3 mid corr cond 0.70: b | partial / partial | {'inconclusive': 10} | {'partial': 10} | 0 / 0 | 10 / 0 | 0/10 |
| P12 | C4 above screen: a | joint only / partial | {'joint only': 9, 'inconclusive': 1} | {'inconclusive': 10} | 0 / 0 | 9 / 0 | 1/10 |
| P12 | C4 above screen: b | not identifiable / not identifiable | {'inconclusive': 10} | {'not identifiable': 10} | 0 / 0 | 9 / 0 | 1/10 |
| P12 | C5 below screen: a | partial/joint only / partial | {'inconclusive': 10} | {'inconclusive': 10} | 0 / 0 | 0 / 0 | 10/10 |
| P12 | C5 below screen: b | not identifiable / not identifiable | {'inconclusive': 10} | {'not identifiable': 9, 'inconclusive': 1} | 0 / 0 | 0 / 0 | 10/10 |

Round-3 problems not listed (P1, P3a, P3b, P4, P5, P6, P9): see the JSON; their exact correlations are < 0.6 and their truths are unchanged.

## Part E: re-scored against D-151 (descriptive)

### v2: 80 changed cells of 2340

| Cond | Fit | Variable | D-151 | screened | reason | pair c |
|---|---|---|---|---|---|---|
|  | A|K|box|push|F|pessimistic|primary|log_m | log_m | partial | inconclusive | joint possible | 0.808 [0.787, 0.826] |
|  | A|K|box|push|F|expected|primary|log_m | log_m | inconclusive | joint only |  | 0.915 [0.903, 0.925] |
|  | A|K|box|push|F|expected|primary|log_mu_s | log_mu_s | partial | joint only |  | 0.915 [0.904, 0.925] |
|  | A|K|box|press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.967 [0.962, 0.971] |
|  | A|K|box|press|F|optimistic|primary|log_m | log_m | partial | joint only |  | 0.926 [0.909, 0.942] |
|  | A|K|box|press|F|pessimistic|primary|log_m | log_m | not identifiable | inconclusive | joint possible (guard band) | – |
|  | A|K|cylinder|push|F|pessimistic|primary|log_mu_s | log_mu_s | partial | inconclusive | joint possible (guard band) | – |
|  | A|K|cylinder|push|F|expected|primary|log_mu_s | log_mu_s | partial | joint only |  | 0.918 [0.904, 0.929] |
|  | A|K|cylinder|strike|V|optimistic|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.846 [0.830, 0.860] |
|  | A|K|cylinder|strike|V|optimistic|primary|log_tau | log_tau | partial | inconclusive | joint possible | 0.846 [0.830, 0.860] |
|  | A|K|cylinder|strike|V|expected|primary|log_tau | log_tau | partial | inconclusive | joint possible (guard band) | – |
|  | A|K|cylinder|strike|F|pessimistic|primary|log_tau | log_tau | partial | inconclusive | joint possible (guard band) | – |
|  | A|K|cylinder|press|F|optimistic|primary|zeta | zeta | inconclusive | joint only |  | 0.960 [0.951, 0.966] |
|  | A|K|cylinder|press|F|pessimistic|primary|log_m | log_m | not identifiable | inconclusive | joint possible (guard band) | – |
|  | A|K|sphere|press|F|expected|primary|log_m | log_m | partial | inconclusive | joint possible | 0.933 [0.926, 0.939] |
|  | A|K|sphere|press|F|expected|primary|zeta | zeta | partial | joint only |  | 0.962 [0.959, 0.965] |
|  | A|K|sphere|press|F|pessimistic|primary|log_m | log_m | not identifiable | inconclusive | joint possible | 0.905 [0.897, 0.912] |
|  | A|K|sphere|press|F|optimistic|primary|log_m | log_m | inconclusive | joint only |  | 0.954 [0.949, 0.959] |
|  | A|G|box|push|F|pessimistic|primary|log_m | log_m | partial | inconclusive | joint possible | 0.781 [0.760, 0.802] |
|  | A|G|box|push|F|expected|primary|log_m | log_m | inconclusive | joint only |  | 0.903 [0.893, 0.913] |
|  | A|G|box|push|F|expected|primary|log_mu_s | log_mu_s | partial | joint only |  | 0.903 [0.893, 0.913] |
|  | A|G|box|push|F|optimistic|primary|log_mu_s | log_mu_s | partial | joint only |  | 0.939 [0.932, 0.944] |
|  | A|G|box|lift|F|optimistic|primary|log_g | log_g | partial | joint only |  | 0.993 [0.992, 0.993] |
|  | A|G|box|drop|F|optimistic|primary|log_g | log_g | inconclusive | joint only |  | 0.976 [0.973, 0.978] |
|  | A|G|box|press|F|optimistic|primary|log_m | log_m | partial | joint only |  | 0.942 [0.928, 0.953] |
|  | A|G|box|drop|F|expected|primary|log_g | log_g | not identifiable | inconclusive | joint possible (guard band) | – |
|  | A|G|box|press|F|pessimistic|primary|zeta | zeta | not identifiable | inconclusive | joint possible | 0.941 [0.936, 0.946] |
|  | A|G|cylinder|push|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.922 [0.913, 0.929] |
|  | A|G|cylinder|push|F|pessimistic|primary|log_m | log_m | partial | inconclusive | joint possible | 0.792 [0.769, 0.813] |
|  | A|G|cylinder|push|F|pessimistic|primary|log_mu_s | log_mu_s | partial | inconclusive | joint possible | 0.792 [0.771, 0.813] |
|  | A|G|cylinder|strike|V|expected|primary|log_tau | log_tau | partial | inconclusive | joint possible (guard band) | – |
|  | A|G|cylinder|strike|V|optimistic|primary|log_tau | log_tau | partial | inconclusive | joint possible (guard band) | – |
|  | A|G|cylinder|strike|F|expected|primary|log_tau | log_tau | partial | inconclusive | joint possible (guard band) | – |
|  | A|G|cylinder|strike|F|pessimistic|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.926 [0.919, 0.932] |
|  | A|G|cylinder|strike|F|pessimistic|primary|log_tau | log_tau | partial | inconclusive | joint possible (guard band) | – |
|  | A|G|cylinder|lift|F|optimistic|primary|log_g | log_g | partial | joint only |  | 0.993 [0.992, 0.994] |
|  | A|G|cylinder|lift|F|expected|primary|log_g | log_g | inconclusive | joint only |  | 0.994 [0.994, 0.995] |
|  | A|G|cylinder|drop|F|optimistic|primary|log_g | log_g | not identifiable | joint only |  | 0.982 [0.977, 0.985] |
|  | A|G|cylinder|drop|F|expected|primary|log_g | log_g | not identifiable | inconclusive | joint possible (guard band) | – |
|  | A|G|cylinder|press|F|pessimistic|primary|log_m | log_m | not identifiable | inconclusive | joint possible (guard band) | – |
|  | A|G|cylinder|press|F|pessimistic|primary|zeta | zeta | not identifiable | inconclusive | joint possible | 0.952 [0.948, 0.955] |
|  | A|G|sphere|lift|F|optimistic|primary|log_g | log_g | inconclusive | joint only |  | 0.994 [0.993, 0.994] |
|  | A|G|sphere|press|F|optimistic|primary|log_m | log_m | inconclusive | joint only |  | 0.979 [0.973, 0.984] |
|  | A|G|sphere|press|F|pessimistic|primary|log_m | log_m | not identifiable | inconclusive | joint possible | 0.908 [0.901, 0.915] |
|  | A|G|sphere|press|F|pessimistic|primary|zeta | zeta | not identifiable | inconclusive | joint possible | 0.918 [0.910, 0.925] |
|  | S|K|box|push|F|expected|generic|log_m | log_m | inconclusive | joint only |  | 0.869 [0.847, 0.885] |
|  | S|K|box|push|F|expected|generic|log_mu_s | log_mu_s | partial | joint only |  | 0.869 [0.848, 0.886] |
|  | A|G|sphere|press|F|expected|primary|log_m | log_m | partial | joint only |  | 0.930 [0.922, 0.937] |
|  | S|K|box|press|F|expected|generic|log_m | log_m | not identifiable | inconclusive | joint possible (guard band) | – |
|  | S|K|box|press|F|expected|generic|zeta | zeta | not identifiable | inconclusive | joint possible | 0.935 [0.930, 0.941] |
|  | S|K|cylinder|push|F|expected|generic|log_m | log_m | inconclusive | joint only |  | 0.894 [0.881, 0.906] |
|  | S|K|cylinder|push|F|expected|generic|log_mu_s | log_mu_s | partial | joint only |  | 0.894 [0.881, 0.906] |
|  | S|K|cylinder|strike|V|expected|generic|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.822 [0.806, 0.838] |
|  | S|K|cylinder|strike|V|expected|generic|log_tau | log_tau | partial | inconclusive | joint possible | 0.822 [0.806, 0.838] |
|  | S|K|cylinder|strike|F|expected|generic|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.834 [0.818, 0.848] |
|  | S|K|sphere|push|F|expected|generic|c_ecc | c_ecc | partial | inconclusive | joint possible (guard band) | – |
|  | S|K|sphere|press|F|expected|generic|log_m | log_m | not identifiable | inconclusive | joint possible (guard band) | – |
|  | S|K|sphere|press|F|expected|generic|zeta | zeta | not identifiable | inconclusive | joint possible (guard band) | – |
|  | P|K|box|push+strike|F|expected|primary|log_mu_s | log_mu_s | partial | joint only |  | 0.930 [0.921, 0.938] |
|  | P|K|box|push+press|F|expected|primary|log_m | log_m | inconclusive | joint only |  | 0.922 [0.913, 0.931] |
|  | P|K|box|push+press|F|expected|primary|log_mu_s | log_mu_s | partial | joint only |  | 0.922 [0.913, 0.931] |
|  | P|K|box|push+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.960 [0.951, 0.968] |
|  | P|K|box|strike+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.966 [0.960, 0.971] |
|  | P|K|cylinder|push+press|F|expected|primary|log_mu_s | log_mu_s | partial | joint only |  | 0.913 [0.904, 0.922] |
|  | P|K|cylinder|strike+drop|F|expected|primary|log_mu_T | log_mu_T | not identifiable | inconclusive | joint possible (guard band) | – |
|  | P|K|sphere|push+press|F|expected|primary|zeta | zeta | partial | joint only |  | 0.959 [0.955, 0.964] |
|  | P|K|sphere|strike+press|F|expected|primary|zeta | zeta | partial | joint only |  | 0.977 [0.975, 0.979] |
|  | P|G|box|push+strike|F|expected|primary|log_mu_s | log_mu_s | partial | joint only |  | 0.913 [0.904, 0.923] |
|  | P|K|sphere|drop+press|F|expected|primary|zeta | zeta | partial | joint only |  | 0.970 [0.966, 0.974] |
|  | P|G|box|push+press|F|expected|primary|log_m | log_m | inconclusive | joint only |  | 0.909 [0.896, 0.919] |
|  | P|G|box|push+press|F|expected|primary|log_mu_s | log_mu_s | partial | joint only |  | 0.909 [0.897, 0.919] |
|  | P|G|box|lift+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.973 [0.970, 0.975] |
|  | P|G|box|drop+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.971 [0.969, 0.974] |
|  | P|G|cylinder|push+press|F|expected|primary|log_mu_s | log_mu_s | partial | inconclusive | joint possible (guard band) | – |
|  | P|G|cylinder|lift+drop|F|expected|primary|log_g | log_g | inconclusive | joint only |  | 0.994 [0.993, 0.994] |
|  | P|G|sphere|push+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.956 [0.948, 0.963] |
|  | P|G|sphere|push+lift|F|expected|primary|log_g | log_g | partial | inconclusive | joint possible | 0.993 [0.993, 0.994] |
|  | P|G|sphere|strike+press|F|expected|primary|zeta | zeta | partial | joint only |  | 0.965 [0.958, 0.971] |
|  | P|G|sphere|lift+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.966 [0.958, 0.972] |
|  | P|G|sphere|drop+press|F|expected|primary|zeta | zeta | partial | joint only |  | 0.969 [0.959, 0.975] |

### m12: 5 changed cells of 173

| Cond | Fit | Variable | D-151 | screened | reason | pair c |
|---|---|---|---|---|---|---|
|  | A|G|cylinder|push|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.943 [0.939, 0.947] |
|  | A|G|sphere|lift|F|expected|primary|log_g | log_g | partial | joint only |  | 0.994 [0.993, 0.994] |
|  | A|K|cylinder|press|F|expected|primary|zeta | zeta | partial | joint only |  | 0.958 [0.954, 0.961] |
|  | A|K|cylinder|strike|F|expected|primary|log_tau | log_tau | inconclusive | joint only |  | 0.967 [0.964, 0.969] |
|  | A|K|cylinder|strike|V|expected|primary|log_tau | log_tau | partial | inconclusive | joint possible (guard band) | – |

### T: 47 changed cells of 1920

| Cond | Fit | Variable | D-151 | screened | reason | pair c |
|---|---|---|---|---|---|---|
| T0 | A|K|box|press|F|expected|primary|log_m | log_m | partial | inconclusive | joint possible | 0.941 [0.937, 0.944] |
| T0 | A|K|cylinder|push|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.948 [0.943, 0.952] |
| T0 | A|K|cylinder|strike|V|expected|primary|log_tau | log_tau | partial | inconclusive | joint possible (guard band) | – |
| T0 | A|K|cylinder|press|F|expected|primary|zeta | zeta | partial | joint only |  | 0.958 [0.954, 0.961] |
| T0 | A|K|sphere|press|F|expected|primary|log_m | log_m | partial | joint only |  | 0.937 [0.933, 0.941] |
| T0 | P|K|box|push+strike|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.949 [0.945, 0.953] |
| T0 | P|K|box|strike+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.963 [0.959, 0.965] |
| T0 | P|K|box|lift+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.963 [0.959, 0.967] |
| T0 | P|K|cylinder|push+lift|F|expected|primary|log_mu_T | log_mu_T | not identifiable | inconclusive | joint possible (guard band) | – |
| T0 | P|K|cylinder|push+drop|F|expected|primary|log_mu_T | log_mu_T | not identifiable | inconclusive | joint possible (guard band) | – |
| T0 | P|K|cylinder|push+press|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.943 [0.937, 0.947] |
| T0 | P|K|cylinder|strike+drop|F|expected|primary|log_mu_T | log_mu_T | not identifiable | inconclusive | joint possible (guard band) | – |
| T0n | A|K|box|press|F|expected|primary|log_m | log_m | partial | inconclusive | joint possible | 0.941 [0.938, 0.945] |
| T0n | A|K|cylinder|push|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.948 [0.944, 0.952] |
| T0n | A|K|cylinder|strike|V|expected|primary|log_tau | log_tau | partial | inconclusive | joint possible (guard band) | – |
| T0n | A|K|cylinder|press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.958 [0.954, 0.961] |
| T0n | A|K|sphere|press|F|expected|primary|log_m | log_m | partial | joint only |  | 0.939 [0.936, 0.943] |
| T0n | P|K|box|push+strike|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.951 [0.947, 0.955] |
| T0n | P|K|box|drop+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.963 [0.950, 0.971] |
| T0n | P|K|cylinder|push+drop|F|expected|primary|log_mu_T | log_mu_T | not identifiable | inconclusive | joint possible (guard band) | – |
| T0n | P|K|cylinder|push+press|F|expected|primary|log_mu_s | log_mu_s | partial | joint only |  | 0.941 [0.937, 0.946] |
| T0n | P|K|cylinder|strike+lift|F|expected|primary|log_mu_T | log_mu_T | not identifiable | inconclusive | joint possible (guard band) | – |
| T0n | P|K|cylinder|strike+drop|F|expected|primary|log_mu_T | log_mu_T | not identifiable | inconclusive | joint possible (guard band) | – |
| T0n | P|K|cylinder|strike+press|F|expected|primary|log_mu_T | log_mu_T | not identifiable | inconclusive | joint possible (guard band) | – |
| T1 | A|K|cylinder|push|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.950 [0.945, 0.954] |
| T1 | A|K|cylinder|strike|V|expected|primary|log_tau | log_tau | partial | inconclusive | joint possible (guard band) | – |
| T1 | A|K|cylinder|press|F|expected|primary|zeta | zeta | partial | joint only |  | 0.956 [0.952, 0.959] |
| T1 | A|K|sphere|press|F|expected|primary|log_m | log_m | partial | joint only |  | 0.938 [0.934, 0.942] |
| T1 | P|K|box|push+strike|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.952 [0.948, 0.956] |
| T1 | P|K|box|strike+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.957 [0.953, 0.960] |
| T1 | P|K|cylinder|push+press|F|expected|primary|log_mu_s | log_mu_s | partial | joint only |  | 0.941 [0.936, 0.945] |
| T1 | P|K|cylinder|strike+drop|F|expected|primary|log_mu_T | log_mu_T | not identifiable | inconclusive | joint possible (guard band) | – |
| T1 | P|K|cylinder|strike+press|F|expected|primary|log_mu_T | log_mu_T | not identifiable | inconclusive | joint possible (guard band) | – |
| T2 | A|K|cylinder|push|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.949 [0.945, 0.953] |
| T2 | A|K|cylinder|strike|V|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.838 [0.828, 0.849] |
| T2 | A|K|cylinder|strike|V|expected|primary|log_tau | log_tau | partial | inconclusive | joint possible | 0.838 [0.828, 0.848] |
| T2 | A|K|cylinder|strike|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.965 [0.963, 0.968] |
| T2 | A|K|cylinder|strike|F|expected|primary|log_tau | log_tau | inconclusive | joint only |  | 0.965 [0.962, 0.967] |
| T2 | A|K|cylinder|press|F|expected|primary|log_m | log_m | not identifiable | inconclusive | joint possible (guard band) | – |
| T2 | A|K|sphere|press|F|expected|primary|log_m | log_m | partial | inconclusive | joint possible | 0.931 [0.927, 0.936] |
| T2 | P|K|box|push+strike|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.953 [0.949, 0.957] |
| T2 | P|K|box|strike+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.960 [0.957, 0.963] |
| T2 | P|K|box|drop+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.974 [0.969, 0.978] |
| T2 | P|K|cylinder|push+drop|F|expected|primary|log_mu_T | log_mu_T | not identifiable | inconclusive | joint possible (guard band) | – |
| T2 | P|K|cylinder|push+press|F|expected|primary|log_mu_s | log_mu_s | inconclusive | joint only |  | 0.940 [0.936, 0.945] |
| T2 | P|K|cylinder|strike+drop|F|expected|primary|log_mu_T | log_mu_T | not identifiable | inconclusive | joint possible (guard band) | – |
| T2 | P|K|sphere|push+press|F|expected|primary|zeta | zeta | inconclusive | joint only |  | 0.973 [0.970, 0.975] |

Verdict and reason counts (D-151 vs screened):

- **v2** D-151: {'identifiable': 230, 'inconclusive (calibration)': 265, 'inconclusive (joint possible)': 11, 'inconclusive (near-threshold)': 57, 'inconclusive (straddle)': 205, 'joint only': 21, 'not identifiable': 1340, 'partial': 211}
- **v2** screened: {'identifiable': 230, 'inconclusive (calibration)': 253, 'inconclusive (joint possible (guard band))': 44, 'inconclusive (joint possible)': 36, 'inconclusive (near-threshold)': 40, 'inconclusive (straddle)': 172, 'joint only': 69, 'not identifiable': 1324, 'partial': 172}
- **m12** D-151: {'identifiable': 16, 'inconclusive (calibration)': 11, 'inconclusive (near-threshold)': 8, 'inconclusive (straddle)': 15, 'joint only': 4, 'not identifiable': 97, 'partial': 22}
- **m12** screened: {'identifiable': 16, 'inconclusive (calibration)': 11, 'inconclusive (joint possible (guard band))': 4, 'inconclusive (joint possible)': 1, 'inconclusive (near-threshold)': 5, 'inconclusive (straddle)': 12, 'joint only': 8, 'not identifiable': 97, 'partial': 19}
- **T** D-151: {'identifiable': 295, 'inconclusive (calibration)': 226, 'inconclusive (joint possible)': 6, 'inconclusive (near-threshold)': 81, 'inconclusive (straddle)': 66, 'joint only': 57, 'not identifiable': 950, 'partial': 239}
- **T** screened: {'identifiable': 295, 'inconclusive (calibration)': 220, 'inconclusive (joint possible (guard band))': 31, 'inconclusive (joint possible)': 7, 'inconclusive (near-threshold)': 60, 'inconclusive (straddle)': 59, 'joint only': 85, 'not identifiable': 938, 'partial': 225}

M12 HP0-2 (descriptive):

- D-151, rule i: {'n_definite': 165, 'n_cells': 188, 'a_pass': True, 'b_pass': False, 'b_len': {'m': True, 'mu_s': True, 'mu_r': False, 'e': True, 'k': True, 'c': True, 'mu_T': False, 'g': True, 'attached': True, 'pinned': True}}
- D-151, rule ii: {'n_definite': 164, 'n_cells': 188, 'a_pass': True, 'b_pass': False, 'b_len': {'m': True, 'mu_s': True, 'mu_r': False, 'e': True, 'k': True, 'c': True, 'mu_T': False, 'g': True, 'attached': True, 'pinned': True}}
- screen, rule i: {'n_definite': 164, 'n_cells': 188, 'a_pass': True, 'b_pass': False, 'b_len': {'m': True, 'mu_s': True, 'mu_r': False, 'e': True, 'k': True, 'c': True, 'mu_T': False, 'g': True, 'attached': True, 'pinned': True}}
- screen, rule ii: {'n_definite': 163, 'n_cells': 188, 'a_pass': True, 'b_pass': False, 'b_len': {'m': True, 'mu_s': True, 'mu_r': False, 'e': True, 'k': True, 'c': True, 'mu_T': False, 'g': True, 'attached': True, 'pinned': True}}
