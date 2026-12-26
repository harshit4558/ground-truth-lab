# Strategy: twin worlds, literature check (v4, 2026-12-26)

**Status:** PROPOSED direction, not decided. Nothing built.
**Question:** has anyone tested whether an interactive world model predicts *both* outcomes while two hidden explanations are still possible, and then settles after the action that separates them?
**Method:** 12 web searches; abstracts of 14 further papers read, and the closest ones searched by keyword (not read end to end). Not a systematic review and not a novelty claim.

## Closest work

| Work | Already does | Difference from twin worlds |
|---|---|---|
| ContextWorld ([2612.01530](https://arxiv.org/abs/2612.01530), 1 Dec 2026) | Pairs with the same current observation and future actions but different hidden dynamics, for action-conditioned world models; includes contact friction and arm mass | The history differs between the two members and is meant to identify the condition. Scores which future is closer. Found no test where the history leaves the answer open, and no scoring of predicted probabilities |
| PAWBench ([2608.27345](https://arxiv.org/abs/2608.27345)) | Scores whether repeated rollouts match the true distribution of outcomes | Requires visible randomness (coins, spinners) and explicitly excludes hidden initial conditions; video generators, no interaction history |
| BRDPN ([1909.03785](https://arxiv.org/abs/1909.03785)) and follow-up ([2102.02100](https://arxiv.org/abs/2102.02100)) | Robot pushes objects, infers which are joined, corrects its belief, predicts motion; real robot | "Belief" is the current estimate of the relation; found no calibration or "still open" scoring |
| Physion++ ([2306.15668](https://arxiv.org/abs/2306.15668)) | Paired trials with hidden mass, friction, elasticity (pairing as described by ContextWorld) | Passive video |
| Physically Viable World Models ([2605.30542](https://arxiv.org/abs/2605.30542)) | Fixed visible scene, varied hidden physics; argues a model should return uncertainty when underdetermined | Mostly an argument for a design; found no scored test of that behaviour |
| When Can World Models Recover Physical Laws? ([2610.06877](https://arxiv.org/abs/2610.06877)) | Theory: recovery is possible exactly when every pair of laws is experimentally distinguishable | No model comparison. It is the theory to cite |
| UWM-JEPA ([2605.25313](https://arxiv.org/abs/2605.25313)) | World model meant to carry several hidden futures | Hidden-velocity indicator task, not object physics |
| JaCA ([2612.16033](https://arxiv.org/abs/2612.16033)) | Gaussian belief over hidden physics, sharpens with evidence | Conditions the predictor on the belief's *mean*, so one prediction |
| WorldScope ([2609.32456](https://arxiv.org/abs/2609.32456)), TRAPSBench ([2608.13167](https://arxiv.org/abs/2608.13167)) | Several possible worlds from partial views; matched pairs with a score that zeroes always-answer and always-abstain | Vision-language models; scene layout and passive video, not robot interaction |

Choosing experiments to separate rival models is decades old (T-optimal design, Atkinson and Fedorov 1975, as cited in [1309.4652](https://arxiv.org/abs/1309.4652)). It cannot be the contribution.

## Reading
- **Taken:** look-alike pairs with different physics; testing whether history is used; scoring outcome distributions; attached-or-not beliefs; abstention scoring.
- **Open as far as these searches show:** interaction history that provably does *not* settle the hidden physics, with the model scored on whether its predictions cover both outcomes in the right proportion, and on settling after the separating action.
- The gap is **narrow**: one step from ContextWorld plus PAWBench. Either group could add it.

## Narrowed proposal (PROPOSED)
1. Contribution is honest prediction under unresolved physics, not action choice and not pairs as such.
2. The correct answer is known: with equal prior odds and an uninformative history the right prediction is an even split; partly informative histories have a computable reference.
3. Three pairs first: pinned/resting (safest: press uninformative, push and lift 0.97-1.00 in E0a v2); attached/touching (push 0.83, lift 0.56 in the messier E0a v2 m12 setup, so needs a cleaner design); high/low CoM (level hold vs tilt; not yet tested as a pair).
4. Gate, fixed before running: best detector near chance before the separating action, near perfect after.
5. No model is trained in Phase 0. Testing existing world models needs separate owner approval.

## Before locking
Read ContextWorld and PAWBench end to end, including code; check papers citing them; read BRDPN's follow-up in full.

**Scope statement (S4):** Phase 0 results describe in-principle learnability in the simulator, not evidence that a model can learn it.
