"""
Record labelled evaluation clips with the webcam (dataset constitution).

Each clip contains ONE move performed a known number of times (or a negative
"none" clip: lying in bed, walking around, stretching randomly, another person
moving...). The label is appended to data/clips/labels.csv:

    clip,move,expected,split,person,conditions

  expected = number of repetitions for rep moves,
             1 if the hold was performed (for at least the default time), 0 otherwise.

Examples
--------
  python tools/record_clips.py --move squat --expected 3 --person sary --conditions "dim light"
  python tools/record_clips.py --move none --seconds 15 --split test --conditions "lying in bed"

Keep the `test` split for clips filmed on a different day / room / person and
never look at them while tuning thresholds (cahier des charges §4.4).
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.moves import MOVE_LIBRARY  # noqa: E402

CLIPS_DIR = "data/clips"
LABELS = os.path.join(CLIPS_DIR, "labels.csv")
FIELDS = ["clip", "move", "expected", "split", "person", "conditions"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--move", required=True, choices=list(MOVE_LIBRARY) + ["none"])
    ap.add_argument("--expected", type=int, default=None, help="reps performed (rep moves) or 1/0 (holds)")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--person", default="p1")
    ap.add_argument("--conditions", default="", help="free text: light, distance, clothes, room...")
    ap.add_argument("--seconds", type=float, default=12.0)
    ap.add_argument("--countdown", type=int, default=3)
    ap.add_argument("--camera", type=int, default=0)
    args = ap.parse_args()

    expected = args.expected
    if expected is None:
        expected = 0 if args.move == "none" else (1 if MOVE_LIBRARY[args.move].kind == "hold"
                                                  else int(MOVE_LIBRARY[args.move].default_target))

    out_dir = os.path.join(CLIPS_DIR, args.split)
    os.makedirs(out_dir, exist_ok=True)
    name = f"{args.move}_{args.person}_{datetime.now():%Y%m%d_%H%M%S}.mp4"
    path = os.path.join(out_dir, name)

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit("Cannot open camera")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    fps = fps if 1 < fps < 120 else 30.0
    writer = None
    label = "none (negative)" if args.move == "none" else MOVE_LIBRARY[args.move].name
    t_start = time.monotonic() + args.countdown
    print(f"[INFO] Recording '{label}' x{expected} for {args.seconds:.0f}s -> {path}  (ESC aborts)")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.monotonic()
        preview = cv2.flip(frame, 1)
        if now < t_start:
            cv2.putText(preview, f"{label}: starting in {int(t_start - now) + 1}", (30, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (40, 150, 255), 3, cv2.LINE_AA)
        else:
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(frame)  # raw (un-mirrored) frame, like the app sees it
            left = args.seconds - (now - t_start)
            cv2.circle(preview, (40, 50), 14, (0, 0, 255), -1)
            cv2.putText(preview, f"REC {label}  {left:4.1f}s", (65, 62), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                        (255, 255, 255), 2, cv2.LINE_AA)
            if left <= 0:
                break
        cv2.imshow("record clip", preview)
        if cv2.waitKey(1) & 0xFF == 27:
            print("[INFO] Aborted, nothing saved.")
            if writer is not None:
                writer.release()
                os.remove(path)
            cap.release()
            cv2.destroyAllWindows()
            return
    cap.release()
    cv2.destroyAllWindows()
    if writer is None:
        sys.exit("No frame recorded")
    writer.release()

    new = not os.path.exists(LABELS)
    with open(LABELS, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({"clip": os.path.relpath(path, CLIPS_DIR).replace("\\", "/"), "move": args.move,
                    "expected": expected, "split": args.split, "person": args.person,
                    "conditions": args.conditions})
    print(f"[DONE] Saved {path} and labelled it in {LABELS}")


if __name__ == "__main__":
    main()
