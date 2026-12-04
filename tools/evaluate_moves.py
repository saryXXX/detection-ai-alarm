"""
Quantitative evaluation of the move recognition on labelled clips
(data/clips/labels.csv, recorded with tools/record_clips.py).

For every clip:
  1. the pose model + ByteTrack extract the sleeper's landmarks on every frame
     (cached in output/cache/<model>/ so thresholds can be re-evaluated instantly);
  2. EVERY move detector of the library is run on the sequence:
       hold move -> "detected" if the posture was held >= its default duration
       rep move  -> number of repetitions counted ("detected" if >= 1)
  3. predictions are compared with the label.

Metrics
  * per move: precision / recall / F1 of "move detected"  (a clip of another move
    or a negative clip that triggers the detector is a false positive = cheating
    the alarm would be possible)
  * rep moves: count MAE, exact-count accuracy, +-1 accuracy
  * tracking: frames with the sleeper detected, ID switches, visible keypoints,
    inference time / FPS
  * several models can be compared in one run (--models)

Usage
-----
  python tools/evaluate_moves.py --split dev
  python tools/evaluate_moves.py --split test --models yolo11n-pose.pt yolo11s-pose.pt yolov8n-pose.pt
Reports are written to reports/evaluation_<split>.md / .json
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.challenge import HoldRunner, RepRunner  # noqa: E402
from src.config import load_settings  # noqa: E402,F401  (registers taught moves)
from src.enhance import prepare_frame  # noqa: E402
from src.geometry import Pose  # noqa: E402
from src.moves import MOVE_LIBRARY, build_move, load_move_overrides  # noqa: E402
from src.pose_tracker import PoseTracker  # noqa: E402
from src.video_source import VideoSource  # noqa: E402

CLIPS_DIR = "data/clips"
LABELS = os.path.join(CLIPS_DIR, "labels.csv")


def extract(clip_path: str, model: str, imgsz: int, cache_dir: str) -> dict:
    os.makedirs(cache_dir, exist_ok=True)
    cache = os.path.join(cache_dir, os.path.basename(clip_path) + ".npz")
    if os.path.exists(cache) and os.path.getmtime(cache) > os.path.getmtime(clip_path):
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    tracker = PoseTracker(model_name=model, imgsz=imgsz)
    src = VideoSource(clip_path)
    if not src.open():
        raise FileNotFoundError(clip_path)
    kps, ts, ids, ms, n_persons = [], [], [], [], []
    while True:
        ok, frame, t = src.read()
        if not ok:
            break
        frame, _ = prepare_frame(frame, True)
        tf = tracker.update(frame, t)
        ts.append(t)
        ms.append(tf.infer_ms)
        n_persons.append(len(tf.persons))
        if tf.target is None:
            kps.append(np.full((17, 3), np.nan))
            ids.append(-2)
        else:
            kps.append(tf.target.kps)
            ids.append(-1 if tf.target.track_id is None else tf.target.track_id)
    src.release()
    out = {"kps": np.array(kps), "t": np.array(ts), "ids": np.array(ids), "ms": np.array(ms),
           "n_persons": np.array(n_persons), "fps": np.array(src.fps)}
    np.savez_compressed(cache, **out)
    return out


def poses_of(seq: dict, kp_threshold: float = 0.5):
    for kp, t, tid in zip(seq["kps"], seq["t"], seq["ids"]):
        yield (None if tid == -2 else Pose(kp, kp_threshold, int(tid))), float(t)


def run_detectors(seq: dict, overrides: dict) -> dict:
    preds = {}
    for key in MOVE_LIBRARY:
        move = build_move(key, overrides)
        if move.kind == "hold":
            r = HoldRunner(move, move.default_target)
            first = None
            for pose, t in poses_of(seq):
                r.update(pose, t)
                if r.done and first is None:
                    first = t
                    break
            preds[key] = {"detected": r.done, "value": float(r.best), "time_to_detect": first}
        else:
            r = RepRunner(move, None)
            for pose, t in poses_of(seq):
                r.update(pose, t)
            preds[key] = {"detected": r.count >= 1, "value": r.count,
                          "time_to_detect": r.rep_times[0] if r.rep_times else None}
    return preds


def tracking_stats(seq: dict) -> dict:
    ids = seq["ids"]
    present = ids != -2
    real = ids[(ids >= 0)]
    switches = int(np.sum(real[1:] != real[:-1])) if len(real) > 1 else 0
    vis = [(np.nan_to_num(k[:, 2]) >= 0.5).sum() for k, p in zip(seq["kps"], present) if p]
    return {"frames": int(len(ids)), "detected_rate": float(present.mean()) if len(ids) else 0.0,
            "id_switches": switches, "mean_visible_kps": float(np.mean(vis)) if vis else 0.0,
            "mean_ms": float(np.median(seq["ms"][1:] if len(seq["ms"]) > 1 else seq["ms"])) if len(seq["ms"]) else 0.0}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p == p and r == r and p + r else float("nan")
    return p, r, f


def evaluate(rows, model, imgsz, overrides):
    per_clip = []
    for row in rows:
        path = os.path.join(CLIPS_DIR, row["clip"])
        print(f"  [{model}] {row['clip']}")
        seq = extract(path, model, imgsz, os.path.join("output", "cache", os.path.splitext(model)[0] + f"_{imgsz}"))
        per_clip.append({"row": row, "preds": run_detectors(seq, overrides), "track": tracking_stats(seq)})

    moves = {}
    for key, cls in MOVE_LIBRARY.items():
        tp = fp = fn = tn = 0
        errs, ttd = [], []
        for c in per_clip:
            gt = c["row"]["move"] == key and int(c["row"]["expected"]) > 0
            pr = c["preds"][key]
            tp += gt and pr["detected"]
            fp += (not gt) and pr["detected"]
            fn += gt and not pr["detected"]
            tn += (not gt) and not pr["detected"]
            if gt and cls.kind == "reps":
                errs.append(pr["value"] - int(c["row"]["expected"]))
            if gt and pr["time_to_detect"] is not None:
                ttd.append(pr["time_to_detect"])
        p, r, f = prf(tp, fp, fn)
        m = {"positives": tp + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": r, "f1": f,
             "mean_time_to_detect_s": float(np.mean(ttd)) if ttd else None}
        if errs:
            e = np.abs(errs)
            m.update({"count_mae": float(e.mean()), "count_exact": float((e == 0).mean()),
                      "count_within_1": float((e <= 1).mean())})
        moves[key] = m

    tr = [c["track"] for c in per_clip]
    frames = sum(t["frames"] for t in tr)
    tracking = {
        "clips": len(tr), "frames": frames,
        "detected_rate": float(np.average([t["detected_rate"] for t in tr], weights=[t["frames"] for t in tr])) if frames else 0.0,
        "id_switches": int(sum(t["id_switches"] for t in tr)),
        "mean_visible_kps": float(np.mean([t["mean_visible_kps"] for t in tr])) if tr else 0.0,
        "mean_ms": float(np.mean([t["mean_ms"] for t in tr])) if tr else 0.0,
    }
    tracking["fps"] = 1000.0 / tracking["mean_ms"] if tracking["mean_ms"] else 0.0
    return {"model": model, "imgsz": imgsz, "moves": moves, "tracking": tracking,
            "clips": [{"clip": c["row"]["clip"], "label": c["row"]["move"], "expected": c["row"]["expected"],
                       "conditions": c["row"].get("conditions", ""),
                       "predictions": {k: v["value"] for k, v in c["preds"].items()},
                       "detected": [k for k, v in c["preds"].items() if v["detected"]],
                       "tracking": c["track"]} for c in per_clip]}


def fmt(x, pct=False):
    if x is None or (isinstance(x, float) and x != x):
        return "-"
    return f"{100 * x:.0f}%" if pct else (f"{x:.2f}" if isinstance(x, float) else str(x))


def to_markdown(results, split):
    lines = [f"# Move recognition evaluation - split `{split}`", ""]
    lines += ["## Model comparison", "",
              "| Model | imgsz | Macro F1 | Sleeper detected | ID switches | Visible kps | ms/frame (median) | FPS |",
              "|---|---|---|---|---|---|---|---|"]
    for r in results:
        f1s = [m["f1"] for m in r["moves"].values() if m["positives"] and m["f1"] == m["f1"]]
        t = r["tracking"]
        lines.append(f"| {r['model']} | {r['imgsz']} | {fmt(float(np.mean(f1s)) if f1s else None)} | "
                     f"{fmt(t['detected_rate'], True)} | {t['id_switches']} | {t['mean_visible_kps']:.1f}/17 | "
                     f"{t['mean_ms']:.0f} | {t['fps']:.0f} |")
    for r in results:
        lines += ["", f"## Per move - {r['model']}", "",
                  "| Move | Clips (+) | Precision | Recall | F1 | FP | Count MAE | Exact count | +-1 | Time to detect |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for k, m in r["moves"].items():
            lines.append(f"| {MOVE_LIBRARY[k].name} | {m['positives']} | {fmt(m['precision'], True)} | "
                         f"{fmt(m['recall'], True)} | {fmt(m['f1'])} | {m['fp']} | {fmt(m.get('count_mae'))} | "
                         f"{fmt(m.get('count_exact'), True)} | {fmt(m.get('count_within_1'), True)} | "
                         f"{fmt(m['mean_time_to_detect_s'])} |")
        lines += ["", "<details><summary>Per clip</summary>", "",
                  "| Clip | Label | Expected | Detected moves | Conditions |", "|---|---|---|---|---|"]
        for c in r["clips"]:
            det = ", ".join(f"{k}={c['predictions'][k]:g}" if MOVE_LIBRARY[k].kind == "reps" else k
                            for k in c["detected"]) or "-"
            lines.append(f"| {c['clip']} | {c['label']} | {c['expected']} | {det} | {c['conditions']} |")
        lines += ["", "</details>"]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    ap.add_argument("--models", nargs="+", default=["yolo11n-pose.pt"])
    ap.add_argument("--imgsz", type=int, default=640)
    args = ap.parse_args()

    if not os.path.exists(LABELS):
        sys.exit(f"No labels found ({LABELS}). Record clips first with tools/record_clips.py")
    with open(LABELS, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if args.split == "all" or r["split"] == args.split]
    if not rows:
        sys.exit(f"No clip in split '{args.split}'")
    counts = defaultdict(int)
    for r in rows:
        counts[r["move"]] += 1
    print(f"[INFO] {len(rows)} clips: {dict(counts)}")

    overrides = load_move_overrides()
    results = [evaluate(rows, m, args.imgsz, overrides) for m in args.models]
    os.makedirs("reports", exist_ok=True)
    base = os.path.join("reports", f"evaluation_{args.split}")
    with open(base + ".json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=float)
    with open(base + ".md", "w", encoding="utf-8") as f:
        f.write(to_markdown(results, args.split))
    print(f"[DONE] {base}.md / .json")


if __name__ == "__main__":
    main()
