"""Training clips for our ContextWorld model.

A store is a folder with one source (a ContextWorld split or the original PushT data):
  pics.bin, offsets.npy   all pictures, as JPEG bytes
  windows.npy             picture numbers of every clip [clips, 4]: raw steps 0, 5, 10 (current) and 15 (answer)
  pushes.npy              raw commands between the pictures [clips, 3, 5, 2]
  held.npy                True for the held-out clips. Training never draws them
  labels.npz              block pose, hidden property, pair and scene. Only the readouts and the scorer open this file
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gt.cw.eye import CHANNELS, GRID, PICTURE, Eye

RAW, STEPS, ROWS = (0, 5, 10, 15), 5, 20
LINKED = ("pusht-motion-damping",)  # pairs 2k and 2k + 1 are one scene, so they are not independent
HIDDEN = {
    "pusht-contact-friction": "hidden_contact_friction",
    "pusht-motion-damping": "hidden_motion_damping",
}


def scene_of(pair_id: str) -> int:
    """Damping pairs 2k and 2k + 1 are the same scene with the block sliding opposite ways, so they stay together."""
    return int(re.search(r"\d{6}", pair_id).group()) // 2


def is_held(task: str, scene: int) -> bool:
    """One tenth of the Training scenes, by a fixed hash of the number."""
    return int(hashlib.sha256(f"{task}|{scene}".encode()).hexdigest(), 16) % 10 == 0


def jpeg(picture: np.ndarray) -> bytes:
    f = BytesIO()
    Image.fromarray(picture).save(f, "JPEG", quality=95)  # the released ContextWorld pictures are stored this way
    return f.getvalue()


def picture(data: bytes) -> np.ndarray:
    x = np.asarray(Image.open(BytesIO(data)).convert("RGB"), np.uint8)
    if x.shape != (PICTURE, PICTURE, 3):
        raise ValueError(f"picture of shape {x.shape}")
    return x


class Writer:
    """Builds a store in a temporary folder and renames it at the end, so a half-built store is never used."""

    def __init__(self, folder: Path) -> None:
        if folder.exists():
            raise FileExistsError(folder)
        self.final, self.folder = folder, folder.with_name(folder.name + ".part")
        shutil.rmtree(self.folder, ignore_errors=True)  # left over from a build that was interrupted
        self.folder.mkdir(parents=True)
        self.file, self.offsets = (self.folder / "pics.bin").open("wb"), [0]
        self.windows, self.pushes = [], []

    def add_picture(self, data: bytes) -> int:
        self.file.write(data)
        self.offsets.append(self.offsets[-1] + len(data))
        return len(self.offsets) - 2

    def close(self, held: np.ndarray, info: dict, **labels: np.ndarray) -> None:
        self.file.close()
        pushes = np.asarray(self.pushes, np.float32)
        if not np.isfinite(pushes).all() or len(held) != len(self.windows):
            raise ValueError("bad pushes or held-out marks")
        np.save(self.folder / "offsets.npy", np.array(self.offsets, np.int64))
        np.save(self.folder / "windows.npy", np.array(self.windows, np.int64))
        np.save(self.folder / "pushes.npy", pushes)
        np.save(self.folder / "held.npy", held)
        if labels:
            np.savez(self.folder / "labels.npz", **labels)
        info |= {"clips": len(held), "held": int(held.sum()), "pictures": len(self.offsets) - 1}
        (self.folder / "info.json").write_text(json.dumps(info, indent=1))
        self.folder.rename(self.final)


def prepare_contextworld(root: Path, task: str, split: str, out: Path) -> None:
    """Copy one split into a store. The Test split is refused: it stays closed until stage CW4."""
    import lance

    if split not in ("training", "development"):
        raise ValueError("only the training and development splits may be opened")
    table = lance.dataset(str(root / "components" / task / split))
    columns = ["episode_idx", "step_idx", "action", "state", "pair_id", "hidden_mode", HIDDEN[task]]
    t = table.to_table(columns=columns).to_pydict()
    rows = np.lexsort((np.array(t["step_idx"]), np.array(t["episode_idx"]))).reshape(-1, ROWS)
    steps = np.array(t["step_idx"])[rows]
    episodes = np.array(t["episode_idx"])[rows]
    if (steps != np.arange(ROWS)).any() or (episodes != episodes[:, :1]).any():
        raise ValueError("every episode must have exactly 20 steps")
    actions, state = np.array(t["action"], np.float32), np.array(t["state"], np.float64)
    first = rows[:, 0]
    pairs = np.array(t["pair_id"])[first]
    w = Writer(out)
    for part in np.array_split(rows, max(1, len(rows) // 256)):
        taken = table.take(part[:, RAW].ravel().tolist(), columns=["pixels"]).to_pydict()["pixels"]
        numbers = np.array([w.add_picture(b) for b in taken]).reshape(-1, len(RAW))
        w.windows += numbers.tolist()
        w.pushes += list(actions[part[:, : RAW[-1]]].reshape(len(part), 3, STEPS, -1))
    scenes = np.array([scene_of(p) for p in pairs])
    if task in LINKED:  # one scene has one pusher start and one block angle; this is why its pairs stay together
        start = state[first][:, [0, 1, 4]]
        same = np.array([np.ptp(start[scenes == s], 0).max() for s in np.unique(scenes)])
        if (np.bincount(scenes)[np.unique(scenes)] != 4).any() or (same > 1e-3).any():
            raise ValueError("the pairs of a scene are not linked as expected")
    held = np.array([split == "training" and is_held(task, s) for s in scenes])
    w.close(
        held,
        {"task": task, "split": split},
        pose=state[rows[:, RAW]][..., 2:5],
        hidden=np.array(t[HIDDEN[task]], np.float64)[first, 0],
        mode=np.array(t["hidden_mode"])[first],
        pair=pairs,
        scene=scenes,
    )


def _episode(job: tuple[str, int, int]) -> tuple[list[bytes], np.ndarray]:
    import h5py
    import hdf5plugin  # noqa: F401  (decompression filters)

    path, start, length = job
    with h5py.File(path, "r") as f:
        pics = f["pixels"][start : start + length : STEPS]
        action = np.asarray(f["action"][start : start + length], np.float32)
    return [jpeg(p) for p in pics], np.nan_to_num(action)  # commands are missing (NaN) at episode ends


def prepare_original(h5: Path, out: Path, workers: int = 8) -> None:
    """The original PushT data. Clips start at every fifth raw step, so that each picture is stored and encoded once."""
    from multiprocessing import Pool

    import h5py

    with h5py.File(h5, "r") as f:
        lengths, starts = f["ep_len"][:], f["ep_offset"][:]
        if f["pixels"].shape[1:] != (PICTURE, PICTURE, 3) or f["pixels"].dtype != np.uint8:
            raise ValueError(f"unexpected pictures: {f['pixels'].shape} {f['pixels'].dtype}")
    w = Writer(out)
    jobs = [(str(h5), int(s), int(n)) for s, n in zip(starts, lengths, strict=True)]
    with Pool(workers) as pool:
        for pics, action in pool.imap(_episode, jobs, chunksize=8):
            numbers = [w.add_picture(b) for b in pics]
            for k in range(len(numbers) - 3):
                w.windows.append(numbers[k : k + 4])
                w.pushes.append(action[k * STEPS : (k + 3) * STEPS].reshape(3, STEPS, -1))
    w.close(np.zeros(len(w.windows), bool), {"source": h5.name})


class Store:
    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.offsets = np.load(self.folder / "offsets.npy")
        self.windows = np.load(self.folder / "windows.npy")
        self.pushes = np.load(self.folder / "pushes.npy")
        self.held = np.load(self.folder / "held.npy")
        self.data = np.memmap(self.folder / "pics.bin", np.uint8, "r")

    def __len__(self) -> int:
        return len(self.windows)

    def clips(self, held: bool) -> np.ndarray:
        return np.flatnonzero(self.held == held)

    def pictures(self, numbers: np.ndarray, pool: ThreadPoolExecutor | None = None) -> torch.Tensor:
        """uint8 pictures [n, 3, 224, 224]."""
        parts = [self.data[self.offsets[i] : self.offsets[i + 1]].tobytes() for i in np.ravel(numbers)]
        x = np.stack(list((pool.map if pool else map)(picture, parts)))
        return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()

    def labels(self) -> dict[str, np.ndarray]:
        with np.load(self.folder / "labels.npz") as z:
            return dict(z)


def training_only(store: Store) -> Store:
    info = json.loads((store.folder / "info.json").read_text())
    if info.get("split", "training") != "training":
        raise ValueError(f"{store.folder} is not training data")
    return store


def push_scale(stores: list[Store]) -> tuple[np.ndarray, np.ndarray]:
    """Mean and spread of the raw commands, each source counting the same."""
    x = [s.pushes[s.clips(held=False)].reshape(-1, s.pushes.shape[-1]).astype(np.float64) for s in stores]
    mean = np.mean([v.mean(0) for v in x], 0)
    std = np.sqrt(np.mean([((v - mean) ** 2).mean(0) for v in x], 0))
    if not (std > 1e-6).all():
        raise ValueError("the commands never change, so they cannot be scaled")
    return mean.astype(np.float32), std.astype(np.float32)


def draw_clips(stores: list[Store], batch: int, seed: int, step: int) -> list[np.ndarray]:
    """The clips of one training step, half from each source. The same seed and step always give the same clips."""
    rng = np.random.default_rng([seed, step])
    return [rng.choice(s.clips(held=False), batch // len(stores)) for s in stores]


@torch.no_grad()
def encode_store(eye: Eye, store: Store, path: Path, device: torch.device, batch: int = 256) -> None:
    """Turn every picture of a store into its grid once (the eye is frozen)."""
    n = len(store.offsets) - 1
    temporary = path.with_suffix(".part")
    out = np.lib.format.open_memmap(temporary, "w+", np.float16, (n, CHANNELS, GRID, GRID))
    with ThreadPoolExecutor(8) as pool:
        for s in range(0, n, batch):
            x = store.pictures(np.arange(s, min(n, s + batch)), pool).to(device)
            out[s : s + len(x)] = eye.encode(x).float().cpu().numpy()
    out.flush()
    temporary.rename(path)


class GridClips:
    """Clips of a store as grids, read from the encoded file."""

    def __init__(self, store: Store, grids: Path) -> None:
        self.store, self.grids = store, np.load(grids, mmap_mode="r")
        if len(self.grids) != len(store.offsets) - 1:
            raise ValueError("the encoded file does not belong to this store")

    def take(self, clips: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        grids = self.grids[self.store.windows[clips].ravel()].reshape(len(clips), len(RAW), CHANNELS, GRID, GRID)
        return torch.from_numpy(grids), torch.from_numpy(self.store.pushes[clips])


def prefetch(make, steps: range, ahead: int = 8, workers: int = 4) -> Iterator:
    """Run make(step) in background threads and hand the results over in order."""
    with ThreadPoolExecutor(workers) as pool:
        waiting = [pool.submit(make, s) for s in steps[:ahead]]
        for s in range(len(steps)):
            yield waiting.pop(0).result()
            if s + ahead < len(steps):
                waiting.append(pool.submit(make, steps[s + ahead]))
