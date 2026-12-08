"""Phase 5 bridge: the built dataset as PyTorch samples.

This module only reads what ``sms build-dataset`` wrote; it changes nothing in the pipeline.
All the work is in the plain function ``build_example``. ``StormWindows`` is the package's one
class, because PyTorch's DataLoader expects a Dataset object.

Every sample is one window cropped to one patch. Brightness temperatures are normalised with the
fixed affine map from base.yaml, x = (T - offset_K) / scale_K, and invalid pixels are set to 0 with
a validity mask beside them, so losses and metrics can skip them. Two target modes:

    target="all"     the nine hidden frames and their real times t (evaluation)
    target="random"  one hidden frame chosen at random, and its t (training)

    from torch.utils.data import DataLoader
    from sms.torch_data import StormWindows
    train = StormWindows("train", target="random", augment=True)
    loader = DataLoader(train, batch_size=8, shuffle=True, num_workers=4)
    batch = next(iter(loader))     # batch["I0"]: (8, 1, 256, 256), batch["t"]: (8, 1)
"""

from __future__ import annotations

import os

import numpy as np

from .config import from_portable, load_config
from .dataset import core_indices, load_index
from .preprocess import open_segment, read_frames, valid_mask

try:
    from torch.utils.data import Dataset as _Dataset
except ImportError:  # torch is only needed to feed a DataLoader; build_example works without it
    _Dataset = object

TARGET_MODES = ("all", "random")
NOMINAL_CONTEXT_T = {"before": -1.0, "after": 2.0}  # used only as a placeholder when a context frame is absent


def normalize_frames(bt_K: np.ndarray, valid: np.ndarray, offset_K: float, scale_K: float) -> np.ndarray:
    """x = (T - offset) / scale as float32; invalid pixels become 0 (never NaN, so they cannot poison a loss)."""
    x = (bt_K.astype(np.float64) - offset_K) / scale_K
    return np.where(valid, x, 0.0).astype(np.float32)


def augment_arrays(arrays: dict[str, np.ndarray], rng: np.random.Generator) -> dict[str, np.ndarray]:
    """The same random 90-degree rotation and left-right flip applied to every image array (last two axes)."""
    k, flip = int(rng.integers(0, 4)), bool(rng.integers(0, 2))
    out = {}
    for name, a in arrays.items():
        a = np.rot90(a, k, axes=(-2, -1))
        if flip:
            a = a[..., ::-1]
        out[name] = np.ascontiguousarray(a)  # torch cannot wrap negative strides
    return out


def build_example(core_bt_K: np.ndarray, core_valid: np.ndarray, t_fractions: np.ndarray, *,
                  offset_K: float, scale_K: float, target: str = "all",
                  ctx_before: tuple | None = None, ctx_after: tuple | None = None,
                  rng: np.random.Generator | None = None, augment: bool = False) -> dict:
    """One sample as numpy arrays, channel first.

    core_bt_K, core_valid: (n + 1, H, W), the frames I0, hidden..., I1. t_fractions: (n + 1,).
    ctx_before / ctx_after: (bt_K, valid, t) of a real context frame, or None if absent.
    """
    if target not in TARGET_MODES:
        raise ValueError(f"target must be one of {TARGET_MODES}, not {target!r}")
    n = core_bt_K.shape[0] - 1
    if n < 2 or core_valid.shape != core_bt_K.shape or len(t_fractions) != n + 1:
        raise ValueError("expected matching (n + 1, H, W) frames, masks and n + 1 times, with n >= 2")
    rng = rng if rng is not None else np.random.default_rng()
    x = normalize_frames(core_bt_K, core_valid, offset_K, scale_K)[:, None]  # (n + 1, 1, H, W)
    m = core_valid[:, None]
    H, W = core_bt_K.shape[-2:]

    images = {"I0": x[0], "I0_valid": m[0], "I1": x[n], "I1_valid": m[n]}
    if target == "all":
        k = np.arange(1, n)
        images |= {"targets": x[1:n], "targets_valid": m[1:n]}
        scalars = {"t": np.asarray(t_fractions[1:n], dtype=np.float32), "k": k.astype(np.int64)}
    else:
        k = int(rng.integers(1, n))
        images |= {"target": x[k], "target_valid": m[k]}
        scalars = {"t": np.array([t_fractions[k]], dtype=np.float32), "k": np.int64(k)}

    for name, key, ctx in (("before", "I_m1", ctx_before), ("after", "I_2", ctx_after)):
        if ctx is None:
            images |= {key: np.zeros((1, H, W), np.float32), f"{key}_valid": np.zeros((1, H, W), bool)}
            scalars |= {f"has_{key}": False, f"t_{key}": np.float32(NOMINAL_CONTEXT_T[name])}
        else:
            bt, valid, t = ctx
            images |= {key: normalize_frames(bt, valid, offset_K, scale_K)[None], f"{key}_valid": valid[None]}
            scalars |= {f"has_{key}": True, f"t_{key}": np.float32(t)}

    if augment:
        images = augment_arrays(images, rng)
    return images | scalars


def has_context(window: dict) -> bool:
    """Both neighbour frames (10 min before I0 and after I1) exist for this window."""
    return window["ctx_before_available"] == "1" and window["ctx_after_available"] == "1"


class StormWindows(_Dataset):
    """Window x patch samples of one split, read lazily from the segment files.

    events / kinds optionally restrict to some event ids or patch kinds ("cold_centred", "random").
    Call set_epoch(e) once per epoch so random targets and augmentation differ between epochs while
    staying reproducible.
    """

    def __init__(self, split: str, *, target: str = "all", with_context: bool = True, augment: bool = False,
                 seed: int = 0, events=None, kinds=None, cfg: dict | None = None, require_context: bool = False):
        if target not in TARGET_MODES:
            raise ValueError(f"target must be one of {TARGET_MODES}, not {target!r}")
        cfg = cfg or load_config()
        windows, patches = load_index(split)
        by_id = {w["window_id"]: w for w in windows}
        self.items = [(by_id[p["window_id"]], p) for p in patches
                      if p["window_id"] in by_id
                      and (events is None or p["event_id"] in events)
                      and (kinds is None or p["kind"] in kinds)
                      and (not require_context or has_context(by_id[p["window_id"]]))]
        if not self.items:
            raise ValueError(f"no samples for split={split!r}, events={events}, kinds={kinds}")
        self.split, self.target, self.with_context, self.augment = split, target, with_context, augment
        self.seed, self.epoch = seed, 0
        self.offset_K = float(cfg["normalization"]["offset_K"])
        self.scale_K = float(cfg["normalization"]["scale_K"])
        self.usable_dqf = cfg["quality"]["usable_dqf"]
        self._handles: dict = {}
        self._pid = None

    def __len__(self) -> int:
        return len(self.items)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _segment(self, rel_path: str):
        """Open segment files once per worker process (HDF5 handles must not be shared across a fork)."""
        if self._pid != os.getpid():
            self._handles, self._pid = {}, os.getpid()
        ds = self._handles.get(rel_path)
        if ds is None:
            ds = self._handles[rel_path] = open_segment(from_portable(rel_path))
        return ds

    def __getitem__(self, i: int) -> dict:
        w, p = self.items[i]
        r0, c0, size = int(p["row0"]), int(p["col0"]), int(p["size"])
        rs, cs = slice(r0, r0 + size), slice(c0, c0 + size)
        ds = self._segment(w["segment_path"])
        bt, dqf = read_frames(ds, core_indices(w), rs, cs)
        ctx = {}
        for name in ("before", "after"):
            ctx[name] = None
            if self.with_context and w[f"ctx_{name}_available"] == "1":
                cbt, cdqf = read_frames(ds, int(w[f"ctx_{name}_index"]), rs, cs)
                ctx[name] = (cbt, valid_mask(cbt, cdqf, self.usable_dqf), float(w[f"ctx_{name}_offset_gap_units"]))
        rng = np.random.default_rng([self.seed, self.epoch, i])
        sample = build_example(bt, valid_mask(bt, dqf, self.usable_dqf),
                               np.array([float(t) for t in w["t_fractions"].split(";")]),
                               offset_K=self.offset_K, scale_K=self.scale_K, target=self.target,
                               ctx_before=ctx["before"], ctx_after=ctx["after"], rng=rng, augment=self.augment)
        return sample | {"window_id": w["window_id"], "patch_id": p["patch_id"], "event_id": w["event_id"]}

    def close(self) -> None:
        for ds in self._handles.values():
            ds.close()
        self._handles = {}

    def __getstate__(self):  # never pickle open file handles into worker processes
        state = dict(self.__dict__)
        state["_handles"], state["_pid"] = {}, None
        return state
