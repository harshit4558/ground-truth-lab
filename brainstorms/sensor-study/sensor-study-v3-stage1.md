# Sensor study (E0s), stage 1: sensor models and prior work (2026-12-26)

Labels: **V** = read in the source, **S** = from a model-made summary, **E** = ESTIMATE, not sourced. All noise values are 1 SD.

## 1. Wrist force/torque sensors
| Class | Force x,y / z (N) | Torque x,y / z (N·mm) | Source |
|---|---|---|---|
| Precise | 0.05 / 0.05 | 1.2 / 0.4 | Bota SensONE data sheet: noise-free resolution 0.3 N, 7 and 2.5 N·mm, defined as 6 SD at 100 Hz (V, divided by 6) |
| Typical | 0.1 / 0.1 | 5 / 3 | Robotiq FT 300 from 10/2017, manual Table 5-1: SD over 1 s, 100 Hz (V) |
| Our earlier assumption | 0.2 / 0.2 | 10 / 10 | E0c-N |
| Rough | 1.2 / 0.5 | 20 / 30 | Robotiq FT 300 before 10/2017, same table (V) |

**Lesson:** makers quote noise as 1, 3 or 6 SD. Always look up the definition.

## 2. Other values used in stage 2
| Quantity | Precise / typical / rough | Basis |
|---|---|---|
| Force scale error | 0.5 / 1 / 3 % | E |
| Force drift | 0.005 / 0.01 / 0.02 N/s | E, cautious: FT 150 manual says ±3 N over 24 h (V) |
| Reported probe position | 0.03 / 0.1 / 0.3 mm | E |
| Object half-size | 0.3 / 1 / 2 mm | E. Depth cameras: RMSE 1.8-4.2 mm on small printed shapes at 24 inches (S, [1903.09169](https://arxiv.org/html/1903.09169)); fitting a shape averages this down |
| Puck: stated mass and friction | 0.5 % and 5 % | E |
| Aiming error of the robot | 2 mm per axis | E |
| Camera pose | 3 mm, 3°, 10 Hz | unchanged here; varied in stage 3 |

Motion capture for stage 3: about 0.4 mm and 0.23° in a small volume, 0.6 mm and 2.8° over a large one (S, [Sensors 21:3748](https://mdpi.com/1424-8220/21/11/3748), table values to re-check).

## 3. Prior work (six searches, not a systematic review)
- **Closest in method:** press-and-pull tipping fuses wrist force, RGB-D and robot motion for mass, CoM height and table friction on four real objects; largest error 15%. It notes that sliding alone shows only mass × friction. No sensor-by-property analysis (V/S, [2609.33138](https://arxiv.org/html/2609.33138)).
- **Feature-group ablation:** stiffness, viscosity, friction and restitution from a fingertip force sensor; compares feature groups, not sensors ([2210.07721](https://arxiv.org/html/2210.07721), V/S).
- **Structural identifiability from contact motion:** Fazeli et al. 2017: only seen in search extracts; read before any novelty statement.
- **Reading so far:** no study found that maps sensors × quality to certified identifiability of a property set. This supports the study, but is not proof of novelty.

## 4. Stage 2 design (exploratory)
`src/gt/analysis/sensors.py`, `scripts/p0_sensors_*.py`, seeds 520M, 3,000 objects per shape. Every action is simulated once and seen by eight suites with shared noise draws: *known* (E0c-N's help), four that each remove one help (size, probe position, force scale, puck), and three honest suites (precise, typical, rough). The robot aims with a 2 mm error and a wrong size in all of them. Rock is dropped (F-60).
Not modelled: sensor cross-talk, occlusion, slip of the grip, softness of a real finger.
