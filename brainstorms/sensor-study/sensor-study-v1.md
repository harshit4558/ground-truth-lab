# Sensor study (E0s): first research pass, v1 (2026-12-26)

**Status:** raw research, no plan approved. Owner direction (D-158): any sensor type; re-test all earlier work; study how sensors reveal properties; include **outer and inner geometry**.
Labels: **V** = read on the source page; **S** = from a model-made summary of the page or a search extract, re-check before quoting; **I** = own reasoning, to be tested.

## 1. What each sensor could give us
| Sensor | Property | Evidence |
|---|---|---|
| Wrist force/torque | mass, CoM, (weakly) inertia | Real robot, payload identified by difference: mass 1.3%, CoM 2.2%, inertia **42%** error (S, [Real2Sim](https://arxiv.org/html/2503.00370v2)). Slow cobot, simulated: mass 1.3%, CoM 9.8%, inertia 44% (V, [Nadeau et al.](https://arxiv.org/html/2203.00830v3)) |
| Camera touch pad (GelSight type) | local shape, slip, hardness, friction | Hardness error about 4% on hemispheres (S, [MIT](https://dspace.mit.edu/entities/publication/336f8b16-6a08-4d37-b7af-cd94d4fa8e7e)); friction map ([Tac3D](https://arxiv.org/pdf/2202.06211)); online friction during grasps ([2602.02026](https://arxiv.org/abs/2602.02026)) (S, no accuracy found) |
| RGB-D camera | outer shape, pose | Surface error 0.8-5.6 mm (S, [Real2Sim](https://arxiv.org/html/2503.00370v2)) |
| Contact microphone | material, contents, rough shape | 83 objects: material F1 0.76, shape error 8.8 mm; contents shown only as clusters (V, [SonicSense](https://arxiv.org/html/2406.17932v2)) |
| Speaker + microphone through the object | material, contact, internal structure | 9 rods told apart 100%; pose from internal structure only to 20° (V, [VibeCheck](https://arxiv.org/html/2504.15535v1)) |
| mm-wave radar | hidden surfaces inside a closed box | More than 60 objects (V, [New Atlas](https://newatlas.com/electronics/imaging-mmwave-mmnorm-robots)). Reported "96%" **not verified**. It images the surface of a hidden object, not the inside of a solid |
| X-ray / CT | full inside | Not researched yet. Likely the real-world ground truth for inside geometry (I) |

Survey of inertia estimation: [Mavrakis and Stolkin](https://arxiv.org/pdf/1911.04397).

## 2. Our torque-noise assumption against a real sensor
- We assume 10 N·mm random noise per sample plus 5 N·mm offset (force noise 0.2 N and 0.1 N, times 5 cm).
- ATI Mini45, 5 N·m version: resolution 1/752 N·m, about 1.3 N·mm; 20 N·m version about 5.3 N·mm (V, [ATI](https://www.ati-ia.com/products/ft/ft_models.aspx?id=Mini45)).
- So the assumption looks cautious for a good sensor. **Resolution is not total error:** drift, cross-axis error and calibration are not covered. ATI's Nano17 page contradicts itself on torque resolution and is not used.

## 3. Outer and inner geometry
**Outer:** well-trodden: depth cameras reach millimetres and touch fills in hidden sides. Today our studies *give* the size to the estimator, so uncertain outer shape is missing from all results so far (I).

**Inner:** forces and motion can never give a full picture (I, standard rigid-body mechanics). A rigid object's motion depends on its insides only through 10 numbers: mass (1), CoM (3), inertia (6). Different insides with the same 10 numbers behave identically. More accurate force sensors do not change this.

| Level | Question | Route |
|---|---|---|
| G1 | outer shape and size | depth camera, touch |
| G2 | where the weight sits, how spread out | force/torque, rolling, shaking (have CoM; inertia is new) |
| G3 | simple insides from a known family: solid, hollow, one hidden weight | G1 + G2, with a strong assumption about the family |
| G4 | wall thickness, holes, loose parts | vibration and tapping |
| G5 | full picture of the inside | X-ray/CT; radar for non-metal boxes |

Evidence for G4:
- Wall thickness from sound, simulated only: error 0.007-0.062 in relative units, known outer shape (V, [DiffSound](https://arxiv.org/html/2409.13486v1)).
- Interior stiffness and density from video of vibrations: known outer shape; hidden defect located in simulated cubes; real cube judged by eye only (V/S, [Visual Vibration Tomography](https://arxiv.org/html/2104.02735v4)).
- Different shapes can sound almost the same (S, [VibraVerse](https://arxiv.org/pdf/2511.20422)).

## 4. What our simulator can and cannot do
- **Can:** force, torque, motion sensors, depth images, camera rate, a grid of contact forces ([touch grid](https://arxiv.org/pdf/2505.02915); that paper found real readings differed substantially from simulated ones, S).
- **Cannot:** vibration and sound. MuJoCo objects are rigid, so G4 needs a separate vibration calculation (I). Radar and X-ray need their own models too.

## 5. Possible new angle (needs a proper novelty search)
No source found here combines outer shape, forces and vibration to certify **which parts of the inside can be known at all, and with which sensors**. That fits our identifiability method. One search pass is not evidence of novelty.

## 6. Open points
1. Read: mmNorm paper, Tac3D, 2602.02026, SonicSense contents section, the Birmingham thesis on non-uniform density.
2. Not searched: CT/X-ray on robots, ultrasound, thermal, capacitive and proximity sensors, event cameras, dielectric sensing.
3. Owner: how far to go for the inside, G3, G4 or G5?
