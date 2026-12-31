# 22: Running CW1 on the GPU machine

**Not started.** It needs three things from the owner: the GPU, the money, and "go". Rules: `reports/cw/prereg_cw1_cw2.md`.

## 1. What to rent
| Need | Why |
|---|---|
| One NVIDIA GPU with 24 GB (A10, RTX 4090 or 5090) | The models are small, so 24 GB is plenty |
| 8 or more processor cores, 64 GB of memory | Unpacking pictures and feeding the GPU |
| 200 GB of fast disk | 24 GB of downloads, 46 GB for the original data unpacked, about 75 GB for the encoded pictures of three eyes |

**Time (ESTIMATE):** counted from the operations in our code (MEASURED: 134 peta-operations per eye, 13 to 15 per short run). At 15 tera-operations a second, three eyes take about 7 hours and the ten short runs about 3. So CW1 may need **about 10 hours on an A10, with a wide range of 5 to 25**, below the planned limit of 45. The speed is a guess until the first run.

## 2. Setup
```bash
git clone https://github.com/harshit4558/ground-truth-lab && cd ground-truth-lab
mkdir -p runs/contextworld && uv venv --python 3.12 runs/contextworld/cwenv && uv pip install --python runs/contextworld/cwenv/bin/python -r requirements-cw.txt
git clone https://github.com/Anguo-star/ContextWorld runs/contextworld/repo && git -C runs/contextworld/repo checkout 7eb848164657b0e643c4e6f452eda2e04f08ed39
export PYTHONPATH=src:scripts:runs/contextworld/repo PY=runs/contextworld/cwenv/bin/python DATA=/data/contextworld WORK=/data/cw1
scripts/test_cw.sh
```
Copy from the laptop (not in git): `runs/contextworld/cw0/hard_v4/` (30 MB) and `runs/contextworld/cw2/confidence_v1/` (13 MB).

**Data. Never download a `test/` folder** (rule until CW4):
```bash
for t in pusht-contact-friction pusht-motion-damping; do for s in training development; do
  hf download ag6666/ContextWorld --repo-type dataset --revision 7333a70f44bbe96ed84ac8dfb565e65766cd2194 \
    --include "components/$t/$s/*" --local-dir $DATA; done; done
hf download quentinll/lewm-pusht pusht_expert_train.h5.zst --repo-type dataset --local-dir /data/original
zstd -d --rm /data/original/pusht_expert_train.h5.zst
```

## 3. The runs, in order
```bash
$PY scripts/cw1.py $WORK prepare --root $DATA --h5 /data/original/pusht_expert_train.h5
for s in 1 2 3; do $PY scripts/cw1.py $WORK eye --seed $s; done
$PY scripts/cw1.py $WORK eye-test                 # stops everything if an eye fails
$PY scripts/cw1.py $WORK search                   # learning rate: 4 short runs
for v in A B; do for s in 1 2 3; do
  $PY scripts/cw1.py $WORK train --version $v --seed $s
  $PY scripts/cw1.py $WORK score --version $v --seed $s --root $DATA; done; done
$PY scripts/cw1.py $WORK report                   # the CW1 decision
```
- **After the first 1,000 steps of the first eye:** read the speed in `eyes/s1/log.jsonl`, work out the hours for CW1, and tell the owner before going on.
- A step that stops because of the machine continues with the same command. Log it in the report. A run marked "failed" is never repeated.
- If the raw-picture check is too weak: `eye-test --width 256`, then `--steps 10000`, then both. Three tries at most.
- Repeat at half the learning rate (once, for A and B together): add `--tag short-halved` to `train`, `score`, `report` and later `compare` and `confidence`. From then on the code uses the halved rate everywhere and refuses the old one. Long runs: `--tag long --steps N`.
- CW2 decisions: `compare --version B --base B0`, and `confidence --version D --base B` with the real version names.
- Copy `eyes/`, `runs/`, `scores/`, `eye_test/` and `search.json` back to the laptop, then stop paying for the machine.

## 4. After CW1
Independent review of the results (`CLAUDE.md`), then the report to the owner. CW2 starts with the hours measured here.
