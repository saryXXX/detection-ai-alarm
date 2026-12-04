"""
Moves taught by demonstration (few-shot, no neural-network training).

Teaching (see src/teacher.py for the guided recording):
  * a few seconds of the user standing NORMALLY (neutral pose, used to calibrate);
  * a few DEMOS of the new move.

Learning
  HOLD move -> template = mean feature vector of the demo frames.
  REP move  -> the demo frames are split into 2 KEY POSITIONS with 2-means
               clustering ("start" = the cluster the demo begins in, "peak" =
               the other one). Live frames are matched to the nearest key position
               and the existing rep state machine counts start -> peak -> start.

  Relevance: a feature group matters if it differs between the two key
  positions (reps) or from the neutral pose (holds). Relevant groups get full
  weight and must be visible; the others get a small weight and are optional,
  so an arm move still works when the legs are out of view.

  Thresholds are CALIBRATED from the data, never hand-tuned:
    - large enough to accept the user's own demo frames (spread of each cluster),
    - small enough to reject the neutral pose / the other key position.
  Teaching fails with a clear message when the move cannot be told apart
  (e.g. "the pose is too close to your normal position").

The learnt move is saved as JSON in configs/custom_moves/ and registered in
MOVE_LIBRARY: it appears in the routine editor, the CLI and the evaluator like
any built-in move.
"""

import json
import os
import re
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.geometry import Pose
from src.moves import MOVE_LIBRARY, Check, Move
from src.pose_features import GROUP_NAMES, LEG_GROUPS, N_GROUPS, group_keypoints, pose_features

CUSTOM_DIR = "configs/custom_moves"
RELEVANCE_MIN = 0.3      # feature change (unit-vector distance) that makes a group relevant
OPTIONAL_WEIGHT = 0.3    # weight of non-relevant but visible groups
MIN_VISIBLE_FRAC = 0.7   # a group must be visible in this share of demo frames to be used
MATCH_AT_THRESHOLD = 0.6  # displayed match score exactly at the acceptance threshold
MAX_GROUP_NOISE = 0.6    # a group jittering more than this (e.g. hallucinated legs under a desk) is ignored
EFFECT_MIN = 2.0         # a group is relevant only if its change is >= EFFECT_MIN x its own jitter
HOLD_TRIM = 0.15         # share of each hold demo dropped at the start (still settling into the pose)


class TeachError(Exception):
    """Raised when the demos are not good enough to learn a reliable move."""


# ═══════════════════════════════════════════════════════════════ learning
FrameFeat = Tuple[np.ndarray, np.ndarray]  # (features (G,2), valid (G,))

# Every key position is a template {t: mean direction (G,2), p: probability each group is VISIBLE (G,)}.
# Visibility is part of the pose: someone waking up in bed close to the webcam may show only the
# head when lying still and the arms only when raising them, so "the arms came into view" or
# "the shoulders left the picture" are learnt like any change of direction. Groups that are never
# visible (legs under the blanket) cost nothing; groups that flicker (hallucinated legs) are ignored.
MISS_COST = 1.0  # squared cost of a visibility mismatch (= a ~60 deg direction error)


def _stack(frames: Sequence[FrameFeat]) -> Tuple[np.ndarray, np.ndarray]:
    F = np.array([f for f, _ in frames], float)
    V = np.array([v for _, v in frames], bool)
    return F, V


def _masked_mean(F: np.ndarray, V: np.ndarray) -> np.ndarray:
    w = V[..., None].astype(float)
    return (F * w).sum(0) / np.maximum(w.sum(0), 1e-9)


def _template(F: np.ndarray, V: np.ndarray) -> dict:
    return {"t": _masked_mean(F, V), "p": V.mean(0)}


def _group_costs(F: np.ndarray, V: np.ndarray, tp: dict) -> np.ndarray:
    """Squared cost of every frame x group against a template (N,G)."""
    t, p = np.asarray(tp["t"]), np.asarray(tp["p"])
    d2 = ((F - t) ** 2).sum(-1)
    vis = V.astype(float)
    return vis * (p * d2 + (1 - p) * MISS_COST) + (1 - vis) * p * MISS_COST


def _dist_rows(F, V, tp, weights, relevant=None) -> np.ndarray:
    """Weighted RMS distance of every frame to a template (N,).

    Relevant groups use the presence-aware cost. Optional groups (relevant=False) only add their
    direction error when visible in both the frame and the template: legs hidden under the blanket,
    or appearing when you stand up, never count against you."""
    if relevant is None:
        c, w = _group_costs(F, V, tp), np.broadcast_to(weights, V.shape)
    else:
        p = np.asarray(tp["p"])
        d2 = ((F - np.asarray(tp["t"])) ** 2).sum(-1)
        opt = V & (p >= 0.5) & ~relevant
        c = np.where(relevant, _group_costs(F, V, tp), d2)
        w = weights * (relevant | opt)
    return np.sqrt((c * w).sum(1) / np.maximum(w.sum(1), 1e-9))


def _group_scale(F, V, tp, q=75) -> np.ndarray:
    """Per-group typical distance of frames to a template (G,)."""
    return np.sqrt(np.percentile(_group_costs(F, V, tp), q, axis=0))


def _two_means(F: np.ndarray, V: np.ndarray, iters: int = 20) -> np.ndarray:
    """2-means with the presence-aware distance. Init: first frame and the frame farthest from it."""
    w = np.ones(F.shape[1])
    c0 = {"t": F[0], "p": V[0].astype(float)}
    far = int(np.argmax(_dist_rows(F, V, c0, w)))
    centers = [c0, {"t": F[far], "p": V[far].astype(float)}]
    labels = np.full(len(F), -1)
    for _ in range(iters):
        new = np.stack([_dist_rows(F, V, c, w) for c in centers], 1).argmin(1)
        if (new == labels).all():
            break
        labels = new
        centers = [_template(F[labels == k], V[labels == k]) if (labels == k).any() else centers[k] for k in (0, 1)]
    return labels


def _relevant(change, noise_a, noise_b, usable):
    return usable & (change >= RELEVANCE_MIN) & (change >= EFFECT_MIN * np.maximum(noise_a, noise_b))


def _ser(tp: dict) -> dict:
    return {"t": np.round(tp["t"], 4).tolist(), "p": np.round(tp["p"], 3).tolist()}


def _slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return "custom_" + (s or "move")


def learn_move(
    name: str,
    kind: str,
    demos: Sequence[Sequence[FrameFeat]],
    neutral: Sequence[FrameFeat] = (),
    target: Optional[float] = None,
) -> dict:
    """Learn a move spec from demo frames. Raises TeachError with a user-friendly message."""
    if kind not in ("hold", "reps"):
        raise ValueError("kind must be 'hold' or 'reps'")
    if kind == "hold":  # drop the first frames of each demo: still settling into the pose
        demos = [d[int(len(d) * HOLD_TRIM):] for d in demos]
    frames = [fr for demo in demos for fr in demo]
    if len(frames) < 15:
        raise TeachError("I barely saw you during the demos - get in front of the camera and try again.")
    F, V = _stack(frames)
    if V.mean(0).max() < MIN_VISIBLE_FRAC:
        raise TeachError("I could hardly see you - make sure at least your head and shoulders are in the picture.")
    Fn, Vn = _stack(neutral) if len(neutral) >= 5 else (None, None)

    if kind == "hold":
        tmpl = _template(F, V)
        noise = _group_scale(F, V, tmpl)
        usable = noise <= MAX_GROUP_NOISE
        if Fn is not None:
            change = np.sqrt(_group_costs(Fn, Vn, tmpl).mean(0))  # how unlike the pose your normal posture is
            relevant = _relevant(change, noise, _group_scale(Fn, Vn, _template(Fn, Vn)), usable)
            if not relevant.any():
                raise TeachError("This pose looks the same as your normal position - make the pose more distinct "
                                 "(for example raise your arms or put your hands on your head).")
        else:
            relevant = usable & (tmpl["p"] >= MIN_VISIBLE_FRAC)
        templates = {"ok": tmpl}
        weights = np.where(relevant, 1.0, np.where(usable, OPTIONAL_WEIGHT, 0.0))
        d_in = _dist_rows(F, V, tmpl, weights, relevant)
        spread = float(np.percentile(d_in, 90))
        thr = max(0.12, 1.8 * spread)
        d_neutral = None
        if Fn is not None:
            d_neutral = float(np.median(_dist_rows(Fn, Vn, tmpl, weights, relevant)))
            if d_neutral < 1.3 * max(float(np.percentile(d_in, 75)), 0.08):
                gaps = [float(np.median(_dist_rows(*_stack(d), tmpl, weights, relevant))) for d in demos if len(d) >= 5]
                if gaps and max(gaps) > 0.5 * d_neutral:
                    raise TeachError("Your demos looked different from each other - do exactly the same pose "
                                     "each time and keep still while recording.")
                raise TeachError("This pose is too close to your normal position - exaggerate it a bit.")
            thr = min(thr, 0.55 * d_neutral)
        thresholds = {"ok": thr}
        sequence: List[str] = []
        stats = {"spread": spread, "neutral_distance": d_neutral}
    else:
        labels = _two_means(F, V)
        # the demo starts in the "start" position: the cluster of the first frames
        first = labels[: max(3, len(labels) // 10)]
        start_k = int(np.bincount(first, minlength=2).argmax())
        ka, kb = start_k, 1 - start_k
        if (labels == ka).sum() < 4 or (labels == kb).sum() < 4:
            raise TeachError("I could only see one position - do the full movement several times.")
        Fa, Va, Fb, Vb = F[labels == ka], V[labels == ka], F[labels == kb], V[labels == kb]
        ta, tb = _template(Fa, Va), _template(Fb, Vb)
        noise_a, noise_b = _group_scale(Fa, Va, ta), _group_scale(Fb, Vb, tb)
        change = np.sqrt(0.5 * (_group_costs(Fb, Vb, ta).mean(0) + _group_costs(Fa, Va, tb).mean(0)))
        usable = np.maximum(noise_a, noise_b) <= MAX_GROUP_NOISE
        relevant = _relevant(change, noise_a, noise_b, usable)
        if not relevant.any():
            raise TeachError("The two positions of the move are too similar - make bigger movements.")
        weights = np.where(relevant, 1.0, np.where(usable, OPTIONAL_WEIGHT, 0.0))
        d_ab = 0.5 * float(np.median(_dist_rows(Fb, Vb, ta, weights, relevant)) + np.median(_dist_rows(Fa, Va, tb, weights, relevant)))
        if d_ab < 0.25:
            raise TeachError("The two positions of the move are too similar - make bigger movements.")
        thresholds, spreads = {}, {}
        for key, Fk, Vk, t in (("start", Fa, Va, ta), ("peak", Fb, Vb, tb)):
            spreads[key] = float(np.percentile(_dist_rows(Fk, Vk, t, weights, relevant), 75))  # transitions inflate the tail
            thresholds[key] = min(max(0.1, 1.6 * spreads[key]), 0.42 * d_ab)
        templates = {"start": ta, "peak": tb}
        sequence = ["start", "peak", "start"]
        stats = {"positions_distance": d_ab, "spread": spreads}

    # a move made only of body parts DISAPPEARING would also match someone walking away
    if not any((relevant & (t["p"] >= 0.5)).any() for t in templates.values()):
        raise TeachError("I only saw body parts leave the picture - keep your head and shoulders in view "
                         "and do the move in front of the camera.")

    relevant_idx = [int(i) for i in np.flatnonzero(relevant)]
    shown = [i for i in relevant_idx if max(t["p"][i] for t in templates.values()) >= 0.5]
    kps = sorted({k for i in shown for k in group_keypoints(i)})
    spec = {
        "key": _slug(name),
        "name": name.strip() or "My move",
        "kind": kind,
        "default_target": float(target) if target else (3.0 if kind == "hold" else 3),
        "instruction": f"Do your '{name.strip()}' move like you taught me",
        "weights": weights.round(3).tolist(),
        "relevant": relevant_idx,
        "relevant_names": [GROUP_NAMES[i] for i in relevant_idx],
        "required_keypoints": kps,
        "full_body": bool(set(shown) & LEG_GROUPS),
        "templates": {k: _ser(t) for k, t in templates.items()},
        "thresholds": thresholds,
        "sequence": sequence,
        "stats": stats,
        "n_demo_frames": int(len(frames)),
        "created": datetime.now().isoformat(timespec="seconds"),
        "format": 2,
    }
    if kind == "reps":
        spec["demo_reps_counted"] = count_reps_in_demos(spec, demos)
        if spec["demo_reps_counted"] == 0:
            raise TeachError("I couldn't count a single repetition in your demos - "
                             "make the movement bigger and go all the way back to the start each time.")
    return spec


def count_reps_in_demos(spec: dict, demos: Sequence[Sequence[FrameFeat]]) -> int:
    """Sanity check shown to the user: how many reps the learnt move sees in the demos."""
    move = make_move_class(spec)()
    total = 0
    for demo in demos:
        idx, phase_prev, count, streak, cand = 0, None, 0, 0, None
        seq = spec["sequence"]
        for f, v in demo:
            ph = move.phase_from_features(f, v)
            streak = streak + 1 if ph == cand and ph is not None else (1 if ph is not None else 0)
            cand = ph
            if ph is not None and streak >= 2 and ph != phase_prev:
                phase_prev = ph
                if ph == seq[idx]:
                    idx += 1
                    if idx == len(seq):
                        count, idx = count + 1, 1
        total += count
    return total


# ═══════════════════════════════════════════════════════════════ runtime
class CustomMove(Move):
    """Base class; make_move_class() creates one subclass per taught move."""
    spec: dict = {}
    defaults = {"threshold_scale": 1.0}
    relaxed = {"threshold_scale": 1.3}  # hold hysteresis: easier to stay in the pose than to enter it

    def __init__(self, **overrides):
        super().__init__(**overrides)
        sp = self.spec
        self._w = np.array(sp["weights"], float)
        self._tmpl = {}
        for k, v in sp["templates"].items():
            if isinstance(v, dict):
                self._tmpl[k] = {"t": np.array(v["t"], float), "p": np.array(v["p"], float)}
            else:  # format 1 (direction only): every relevant group expected visible
                p = np.zeros(N_GROUPS)
                p[sp["relevant"]] = 1.0
                self._tmpl[k] = {"t": np.array(v, float), "p": p}
        self._thr = dict(sp["thresholds"])
        self._rel = np.zeros(N_GROUPS, bool)
        self._rel[sp["relevant"]] = True
        self._shown = [i for i in sp["relevant"] if max(t["p"][i] for t in self._tmpl.values()) >= 0.5]

    def distances(self, f: np.ndarray, v: np.ndarray) -> Dict[str, float]:
        F, V = np.asarray(f, float)[None], np.asarray(v, bool)[None]
        return {k: float(_dist_rows(F, V, t, self._w, self._rel)[0]) for k, t in self._tmpl.items()}

    def match_score(self, d: float, key: str) -> float:
        """0..1 display score; equals MATCH_AT_THRESHOLD exactly at the acceptance threshold."""
        thr = self._thr[key] * self.p["threshold_scale"]
        return float(np.clip(1 - (1 - MATCH_AT_THRESHOLD) * d / thr, 0, 1))

    def phase_from_features(self, f, v) -> Optional[str]:
        if not np.any(v):
            return None
        ds = self.distances(f, v)
        k = min(ds, key=ds.get)
        return k if ds[k] <= self._thr[k] * self.p["threshold_scale"] else None

    def _visibility_hint(self, v) -> str:
        missing = [i for i in self._shown if not v[i]]
        if missing and len(missing) * 2 >= len(self._shown):
            from src.pose_features import GROUP_LABELS
            parts = sorted({GROUP_LABELS[i].replace("left ", "").replace("right ", "") for i in missing})
            return " - I can't see your " + ", ".join(parts)
        return ""

    def check(self, pose: Optional[Pose], holding: bool = False) -> Check:
        self.p = self.relaxed_p if holding else self.strict_p
        if pose is None:
            return Check(False, None, "Get up and stand in front of the camera!")
        f, v = pose_features(pose)
        if not v.any():
            return Check(False, None, "Keep your head and shoulders in the picture")
        ds = self.distances(f, v)
        if self.kind == "hold":
            d = ds["ok"]
            score = self.match_score(d, "ok")
            ok = d <= self._thr["ok"] * self.p["threshold_scale"]
            hint = f"Match {score:.0%}" + ("" if ok else f" (need {MATCH_AT_THRESHOLD:.0%})" + self._visibility_hint(v))
            return Check(True, "ok" if ok else None, hint)
        k = min(ds, key=ds.get)
        ph = k if ds[k] <= self._thr[k] * self.p["threshold_scale"] else None
        return Check(True, ph, "")

    def _evaluate(self, pose):  # not used (check() is overridden)
        return None, ""


def make_move_class(spec: dict) -> type:
    attrs = {
        "spec": spec, "key": spec["key"], "name": spec["name"], "kind": spec["kind"],
        "full_body": spec.get("full_body", False), "instruction": spec["instruction"],
        "required": tuple(spec.get("required_keypoints", ())),
        "default_target": spec["default_target"], "taught": True,
    }
    if spec["kind"] == "reps":
        attrs["sequence"] = tuple(spec["sequence"])
        attrs["phase_hints"] = {"start": "Back to the start position", "peak": "Now the other position!"}
    return type("Custom_" + spec["key"], (CustomMove,), attrs)


# ═══════════════════════════════════════════════════════════════ storage
def spec_path(key: str) -> str:
    return os.path.join(CUSTOM_DIR, f"{key}.json")


def save_spec(spec: dict) -> str:
    os.makedirs(CUSTOM_DIR, exist_ok=True)
    path = spec_path(spec["key"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2)
    register(spec)
    return path


def register(spec: dict):
    if spec["key"] in MOVE_LIBRARY and not getattr(MOVE_LIBRARY[spec["key"]], "taught", False):
        raise ValueError(f"'{spec['key']}' clashes with a built-in move")
    MOVE_LIBRARY[spec["key"]] = make_move_class(spec)


def delete_custom(key: str):
    if getattr(MOVE_LIBRARY.get(key), "taught", False):
        MOVE_LIBRARY.pop(key)
    if os.path.exists(spec_path(key)):
        os.remove(spec_path(key))


def custom_keys() -> List[str]:
    return [k for k, c in MOVE_LIBRARY.items() if getattr(c, "taught", False)]


def register_custom_moves(directory: str = CUSTOM_DIR) -> List[str]:
    """Load every saved taught move into MOVE_LIBRARY. Returns the keys loaded."""
    keys = []
    if not os.path.isdir(directory):
        return keys
    for fn in sorted(os.listdir(directory)):
        if fn.endswith(".json"):
            try:
                with open(os.path.join(directory, fn), encoding="utf-8") as f:
                    spec = json.load(f)
                register(spec)
                keys.append(spec["key"])
            except Exception as e:  # a corrupted file must not break the alarm
                print(f"[WARN] skipping custom move {fn}: {e}")
    return keys
