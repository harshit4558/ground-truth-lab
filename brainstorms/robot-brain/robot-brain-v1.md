# Robot brain: from our world model to "tell it, and it does it"

## Quick Context

How the project could **later** become a whole robot brain: you say what you want, it does it, and what makes it different is that it knows the hidden properties of the things it handles. Built on the owner's three-part idea (eyes, general knowledge, physical model) and the coffee machine example.

**Status:** Exploring. Everything here is PROPOSED. The current plan (D-161, `docs/planning/`) is unchanged, and nothing here has been built.

**Success criteria:** the owner can say what the parts are, which we build and which we borrow, what the first test is, and what result would make us stop.

**How to read the evidence.** **[R]** = I found the statement in the paper's own text (the relevant parts, not the whole paper). **[S]** = seen only in a search summary or secondary source. **ESTIMATE** and **PROPOSED** are mine. This is a wide search, not a systematic review, so "I found nobody doing X" is not proof that nobody does.

---

## Session Log

| Version | Date | Energy | Mode | Methods | Summary |
|---|---|---|---|---|---|
| v1 | 2026-12-27 | Deep | Connected | Literature search (about 17 searches, about 30 papers downloaded), assumption check, pre-mortem | The idea holds, but "touch, estimate, act" is already taken; the opening is honest beliefs, memory, and the link to action |

---

## 1. The answer in short

1. **Yes, there is a sensible route.** Do not train a whole robot brain. Borrow the eyes, the general knowledge and the movement model. Build the physical part, its memory, and the link that turns its knowledge into action.
2. **The problem is real.** Today's robot models are weak at hidden properties, and several 2026 papers measure this.
3. **Knowing hidden properties is not enough to be different.** At least six 2026 systems already touch, estimate, then act. PhysGuide is very close to the basic idea.
4. **The link to action is where much of the value is.** Telling a robot model the weight in words barely helps. Using the same kind of number to set the force or choose the movement helps a lot.
5. **Human video is good for how to move and poor for what is hidden.** Video does not record force.
6. **Our best opening (PROPOSED):** a physical memory that knows how sure it is, says when it does not know, keeps a record for each object, and gets quicker each time it meets that object.

---

## 2. The system, using the coffee machine

| Part | Job | At the coffee machine | Build or borrow |
|---|---|---|---|
| **Eyes** | What is there, and where | "That is the machine, the handle, the cup" | Borrow |
| **General** | Knows things, reads the manual, makes the steps | "Fill, lock the handle, put the cup down, press" plus first guesses: "a full cup is about 300 g" | Borrow |
| **Physical model (ours)** | Holds beliefs about hidden properties, predicts what an action will do, picks a useful test | "The handle needs more turning force than I was told. I am fairly sure now" | **Build** |
| **Movement model** | Makes the actual motion | Reach, grip, turn | Borrow, or ready-made skills first |
| **Link (ours)** | Turns beliefs into force limits, speed and choice of motion | "Turn harder but stop at this limit" | **Build** |
| **Memory (ours)** | One record per object, with how sure we are | Next week: starts from what it learned | **Build** |

The loop: **guess → small test → correct → act → compare with the prediction → remember.**

The one addition to the owner's three parts is that *moving* is separate from *knowing*. The physical model says which motion and how hard. Something else must still make the arm move.

### The same loop with a mug (numbers invented)
1. General says: "a mug is about 350 g, but I am not sure".
2. The robot lifts it slightly. The wrist feels 420 g.
3. The belief moves to 420 g and becomes narrow. Friction is still "unknown", because lifting did not test it.
4. The task needs friction (slide it to someone), so it gives a small push first.
5. It slides the mug at the right speed and stores the record.
6. Next time it starts at 420 g. If the mug now feels like 600 g, it notices the change: it is probably full.

Step 3 is the part we care about most: it knows **which** things it still does not know.

---

## 3. What the evidence says

### 3.1 Current robot models are weak at hidden physics
- **RoboTwin-Phys** varies 13 physical attributes over 50 tasks. Five leading models score 76.8–92.8 % when only looks and layout vary, and **31.6–44.2 %** when physics varies too [R, [2609.26292](https://arxiv.org/abs/2609.26292)]. *Caution:* I did not find a test where the models were told the true physics, or a clear statement that they were retrained on varied physics. So the drop is not all "missing knowledge".
- **PhyDEX** (throwing): three models succeed under 3 % of the time. Giving the true properties roughly doubles success in one simpler setting (12.5 → 24 %). Most failures happen **before** the throw [R, [2611.26565](https://arxiv.org/abs/2611.26565)]. So physics knowledge helps but does not rescue a weak movement model.
- **Do VLAs Understand…** finds that seven models hold physical properties weakly inside, and most lift a heavier object the same way as before [R, [2610.06078](https://arxiv.org/abs/2610.06078)].

### 3.2 The most useful finding: how knowledge reaches the action
| Test | Result |
|---|---|
| PhysGuide's estimates written into the prompt of four other models (trained with true values in the prompt) | Only **+0.13 to +4.25 points** [R, [2612.13239](https://arxiv.org/abs/2612.13239), Table 3] |
| PhysGuide itself, with and without its estimates | **68.0 % vs 23.5 %** [R, same paper] |
| MatVLA: true values written in the instruction | Success goes **down** [R, [2612.33271](https://arxiv.org/abs/2612.33271)] |
| MatVLA: the same values used in a simple grip-force rule | Success goes **up** [R, same paper] |
| Phys-ICL: other methods read friction about as accurately | Yet they stall near 70 % vs 80.8 % (one seed) [R, MXI-PhysICL text] |

**Meaning for us:** an accurate weight is not the product. An accurate weight *that changes what the hand does* is. The link has to be designed and tested, not left to a sentence in a prompt.

### 3.3 Your parts already exist separately
- **Eyes + general + movement:** Gemini Robotics 1.5 uses a planner that can search the web and a separate movement model. A generic vision-language model in the planner's place was not reliable enough on long tasks [R, [2510.03342](https://arxiv.org/abs/2510.03342)]. So the general part must be chosen carefully.
- **Coffee, by practice:** π*0.6 made espresso on a commercial machine for 13 hours, with success in the 90 %+ range on that task [R, [2511.14759](https://arxiv.org/abs/2511.14759)]. It learned from demonstrations, corrections and its own practice **on that task**.
- **Coffee, by reading the manual:** AppliancePlan read manuals and ran six real appliances: 40 % task success on average, and 40 % on the coffee machine (10 tasks per appliance) [R, [2608.15863](https://arxiv.org/abs/2608.15863)].

"A robot makes coffee" is therefore not new. **"It read about a machine it had never touched, felt its way to a good result, and was quicker the second time"** would be a much stronger claim. I did not find that shown.

---

## 4. Who is closest to us

| Work | Already does | What I did not find in it |
|---|---|---|
| **PhysGuide** ([2612.13239](https://arxiv.org/abs/2612.13239)) [R] | Language agent runs set touch tests, estimates friction, mass, balance point, inertia and stiffness, then acts. 51.25 % on four real tasks | Any measure of how sure it is; memory across meetings. Tests are fixed per task and estimates are single numbers |
| **AP-SysID** ([2612.07122](https://arxiv.org/abs/2612.07122)) [R] | Small estimator for friction and balance point; plugs into planners; real robot. **Says it could serve as "a physical memory interface"** | A test of that memory across separate meetings |
| **MXI-PhysICL** [R] | Learns physics from ordinary lifts and pushes; ignores what a motion could not reveal | Readable beliefs; memory. I saw simulation tests only |
| **MatVLA** ([2612.33271](https://arxiv.org/abs/2612.33271)) [R] | Guesses material and mass by eye, corrects by a short lift, sets grip force on an **unchanged** model: 18.1 → 61.9 % | Properties beyond gripping; memory; a tested "unknown" |
| **PhysMem** ([2602.20323](https://arxiv.org/abs/2602.20323)) [R] | Robot remembers physical *rules* it has tested; three real tasks | Number beliefs for each object |
| **ROMA** ([2610.06955](https://arxiv.org/abs/2610.06955)) [R] | Feels, taps and looks to learn about objects | Memory per object: **named as their next step** |
| **LEDGER** ([2609.34554](https://arxiv.org/abs/2609.34554)) [R] | Object record kept outside the robot model: 64.3 % vs 45.9 % for the next best | Physical properties |
| **CoRAL** ([2605.02600](https://arxiv.org/abs/2605.02600)), **PhysCaP** ([2608.21031](https://arxiv.org/abs/2608.21031)) | First guess from a language model, then correct [S]; agent decides when to measure [R] | Calibrated beliefs scored against what could be known |
| **DreamSteer** ([2607.02865](https://arxiv.org/abs/2607.02865)) [S] | A world model picks the best of several movements from an unchanged robot model | Hidden properties of each object |

**Taken:** touching to estimate, first guess from a language model, correcting by feel, plugging into another model, choosing between movements with a world model.

**Still looks open (PROPOSED), as a combination:**
1. Beliefs **per object and per relation** (weight, friction, "is it stuck to the table?") whose confidence is correct.
2. Saying **"unknown"**, scored against a measured map of what each action can reveal. Phase 0 is building that map, and I found no equivalent.
3. **Memory across meetings**, including noticing that the object changed.
4. Showing that all this **improves the action** of a general robot model.

**Risk:** two groups (AP-SysID, ROMA) already point at the memory step. I would not count on it staying open. Item 2 is our most defensible part because it rests on work we have already done.

---

## 5. Data: what teaches what

| Data | Teaches | Does not teach | Use |
|---|---|---|---|
| First-person human video | How hands approach, grip, order of steps | Force, weight, friction | Through a model already trained on it |
| Robot demonstrations (DROID, others) | How this kind of arm moves | Mostly no labels for hidden properties | Small fine-tuning |
| **Our simulator** | True hidden properties with every action and result | Real sensor mess | **Main source for the physical model** |
| Glove and touch recordings | Force during human handling | Usually no true mass or friction | Later bridge |
| Small real robot set, weighed objects | Whether any of it is true | Not large | **Final test and small correction** |
| Manuals and web | Parts, steps, typical weights | This exact object | First guess only, always with doubt |

**Why not train on human video ourselves?**
- EgoScale used 20,854 hours and 256 top-end GPUs for its main stage [R, [2602.16710](https://arxiv.org/abs/2602.16710)]. We cannot match that, and need not: NVIDIA says its open GR00T N1.7 was pretrained on 20,000 hours of this data [R, [project page](https://github.com/NVIDIA/Isaac-GR00T)].
- A 2026 survey says video alone "cannot fully determine the forces" [R, [2611.13610](https://arxiv.org/abs/2611.13610)]. EgoReal2Sim says similar-looking handling can involve different loads, and adds force labels using simulation [R, [2612.18100](https://arxiv.org/abs/2612.18100)].

**An idea that could be ours (Raw):** people lift heavy and light things differently. A model could learn a weak first guess of weight from *how a person moves*. I found no robot-learning paper doing exactly this from first-person video after one search. It would be a hint for the first guess, never the answer.

**Licences checked on the dataset or model page:** Egocentric-10K, DROID (LeRobot copy) and SmolVLA are Apache-2.0; Nymeria is non-commercial. EgoForce is non-commercial [S]. EgoDex and EgoVerse (1,362 hours) are **not verified**: check before use.

---

## 6. Route after the current plan (PROPOSED)

Each step has one question and a reason to stop. Exact pass marks get fixed, with the independent review, before each test.

| Step | Build | Question | Stop or rethink if |
|---|---|---|---|
| **0. Finish the current plan** | Hidden-property map, then our world model for solid objects | Does it learn honest beliefs? | Beliefs are not calibrated: nothing below will work |
| **1. The mug test** (simulator) | World model + a few ready-made skills + memory. First guesses from a table, some deliberately wrong | Are there fewer tests on the second meeting with equal success? Does it recover from bad guesses? | Memory gives no saving, or bad guesses stick |
| **2. The link** | Same knowledge, four ways to use it (section 7) | Which link improves the action most? | True values do not help either: wrong tasks |
| **3. Add eyes and general** | Camera model + language model that plans with our skills | "Slide the mug to me" works from a sentence | Most failures are seeing or planning, not physics |
| **4. Add a real movement model** | Open robot model, lightly fine-tuned, with our part attached | Does our part help a model we did not build? | Gain is no better than a simple force rule |
| **5. Real robot** | Borrowed arm with wrist force sensing, weighed objects | Does it survive the real world? | Simulator beliefs are wrong on real objects |
| **6. Coffee machine** | A pod machine first, then espresso | Unknown machine, then the same machine again | This is the showpiece, not the proof |

Pod machine first: cup, pod, lid, button. Espresso adds powder, tamping, heat and pressure, which a solid-object model does not cover.

### Computer needs
| Part | Fits one 24 GB GPU? |
|---|---|
| Our physical model at the discussed 7–30 M size | Yes (ESTIMATE) |
| SmolVLA, 450 M numbers | Yes (ESTIMATE; [size checked](https://huggingface.co/lerobot/smolvla_base)) |
| π0.5, running | Yes: over 8 GB [R, [openpi](https://github.com/Physical-Intelligence/openpi)] |
| π0.5, light fine-tuning | **Borderline: over 22.5 GB** [R] |
| π0.5, full training | No: over 70 GB [R] |
| GR00T N1.7 | Running yes (16 GB+); fine-tuning no (40 GB+ recommended) [R] |

Start with SmolVLA to get the wiring right, then π0.5. The 8 GB laptop is not enough for steps 3 and 4. Leaving the movement model unchanged and putting our part *outside* it, as MatVLA does, is the cheapest route.

---

## 7. The experiment that would prove the difference (PROPOSED)

Same robot model, same objects, same tasks. Only the physical knowledge changes:

1. **Nothing** extra.
2. **Its own recent history**, with no separate physical part.
3. **Ours:** beliefs + "unknown" + memory.
4. **The true values:** the best possible case.

- If 4 is no better than 1, the task does not need hidden physics, so it proves nothing. Varying physics does not by itself make a test need it [R, [2610.32414](https://arxiv.org/abs/2610.32414)].
- Our score is **how much of the gap between 1 and 4 we close**.
- If 2 equals 3, a separate physical module is not needed for success. We would have to say so.

**Four links to compare:** (a) words in the prompt; (b) force and speed limits outside the model; (c) the world model scores several movements and picks one; (d) a trained input into the movement model. My bet is **(b) first, then (c)**; (a) is the weak baseline.

**Measures:** success, damage or drops, number of tests before acting, whether "90 % sure" is right 90 % of the time, correct "unknown" answers, and tests needed on the first, second and fifth meeting.

**Where:** our simulator first, then an outside benchmark (RoboTwin-Phys or PhysVarBench) so that we do not mark our own homework. Whether both can be downloaded and run is **not checked**.

---

## 8. Pre-mortem: it is 2028 and this failed. Why?

| Reason | Guard |
|---|---|
| Someone published it first | Write up the hidden-property map and calibrated beliefs early; repeat the overlap check before each step |
| Knowledge was right but the action did not change | Test the link in step 2, before adding large models |
| The movement model was so weak that physics never mattered | Start with ready-made skills; count failures by cause |
| It worked in the simulator only | Small real check with weighed objects as early as equipment allows |
| It trusted a wrong web guess | Keep misleading objects in training and tests; touch overrides text |
| It remembered the wrong object, or the object changed | Quick check lift before trusting memory; keep doubt growing over time |
| We tried to build everything | Three things only: physical model, link, memory |

---

## 9. Core Tensions
- **Separate module or one big model?** Large labs are moving towards one model trained on everything; π1 (December 2026) trains actions, video and language together [S, [company post](https://www.pi.website/blog/pi1)]. A separate module is easier to check, keeps memory readable and fits our computers. A big model with history may still catch up, which is why arm 2 in section 7 matters.
- **Impressive demo or clean proof?** Coffee is the demo. The mug test is the proof.
- **Whole brain or best part of a brain?** I recommend the best part, one that others can plug in. The whole brain is then assembled around it.

## Ideas Inventory
- **Refined:** mug test; four-way comparison; force and speed limits as the first link.
- **Developing:** world model picks between movements; memory with change detection; general knowledge as a doubtful first guess.
- **Raw:** weak weight guess from how a person lifts; sharing one object's record between robots.
- **Parked:** espresso; soft things and liquids; training on human video ourselves.
- **Eliminated (recommended):** training a full robot model from scratch; claiming "touch, estimate, act" as new; passing properties only as prompt text.

## Decisions Made
None. Proposed for the owner, when ready: build three parts and borrow the rest; make the mug test the first step after the world model.

## Open Questions
1. Is the goal a **whole brain** we own, or the **physical part** that makes other brains better?
2. Which matters more in the first test: fewer tests through memory, or better success through the link?
3. Which arm with wrist force sensing could be borrowed for step 5?
4. Do the outside benchmarks run on hardware we can get, and are their licences suitable?

**Overnight Question:** if a big lab's model could do every task but never knew when it was unsure, what would *yours* do that people would still want?

## Next Steps
1. No change now: finish the current plan.
2. Keep wrist force, "unknown" and per-object records in the world model design, because every later step needs them (they are already in, or proposed for, the plan).
3. Repeat the overlap check when the world model is ready. This field moved within the last month.

*Scope statement (S4): Phase 0 results describe in-principle learnability in the simulator. They are not evidence that a model can learn it, or that a robot can use it.*
