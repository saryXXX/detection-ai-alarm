"""
Teach a new move from the command line (same engine as the app's "Teach a move" tab).

  python tools/teach_move.py --name "Boxing punches" --kind reps
  python tools/teach_move.py --name "Superman" --kind hold --target 4

Flow: 3 s in your normal position (calibration) -> demos with countdowns -> live test.
In the test window: S = save, R = redo, ESC = discard.
"""

import argparse
import os
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.challenge import ChallengeSession  # noqa: E402
from src.config import load_settings  # noqa: E402
from src.custom_moves import make_move_class, save_spec  # noqa: E402
from src.enhance import prepare_frame  # noqa: E402
from src.pose_features import GROUP_LABELS  # noqa: E402
from src.pose_tracker import PoseTracker  # noqa: E402
from src.teacher import MoveTeacher  # noqa: E402
from src.video_source import VideoSource  # noqa: E402

WIN = "Teach a move"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--kind", choices=["hold", "reps"], required=True)
    ap.add_argument("--target", type=float, help="hold seconds / reps used in the routine")
    ap.add_argument("--camera", type=int)
    args = ap.parse_args()

    s = load_settings()
    tracker = PoseTracker(model_name=s.model, imgsz=s.imgsz).warmup()
    src = VideoSource(s.camera_index if args.camera is None else args.camera)
    while True:
        teacher = MoveTeacher(args.name, args.kind, tracker, src, target=args.target, mirror=s.mirror,
                              low_light_boost=s.low_light_boost)
        while not teacher.finished:
            img, _ = teacher.step()
            if img is not None:
                cv2.imshow(WIN, img)
            if cv2.waitKey(1) & 0xFF == 27:
                print("[INFO] Cancelled.")
                return
        if teacher.error:
            print(f"[FAILED] {teacher.error}")
            if input("Try again? [y/N] ").strip().lower() != "y":
                return
            continue

        spec = teacher.spec
        print(f"[LEARNT] '{spec['name']}' ({spec['kind']}) - watches: "
              + ", ".join(GROUP_LABELS[i] for i in spec["relevant"]))
        if spec["kind"] == "reps":
            print(f"         reps counted in your demos: {spec['demo_reps_counted']}")
        print("[TEST] Try it now.  S = save   R = redo   ESC = discard")
        move_cls, target = make_move_class(spec), spec["default_target"]
        sess = None
        while True:
            if sess is None or (sess.done and sess._last_t - sess.finished_at > 1.5):
                sess = ChallengeSession([(move_cls(), target)], absence_reset_s=1e9)
            ok, frame, t = src.read()
            if not ok:
                continue
            frame, boosted = prepare_frame(frame, s.low_light_boost)
            track = tracker.update(frame, t)
            snap = sess.update(track.target, t)
            cv2.imshow(WIN, teacher.vis.render(frame, track, snap, ringing=False, t=t,
                                               title=f"TEST: {spec['name'].upper()}  (S save / R redo / ESC)",
                                               badge="LOW-LIGHT BOOST" if boosted else ""))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("s"), ord("S")):
                print(f"[SAVED] {save_spec(spec)}")
                src.release()
                cv2.destroyAllWindows()
                return
            if key in (ord("r"), ord("R")):
                break
            if key == 27:
                print("[INFO] Discarded.")
                src.release()
                cv2.destroyAllWindows()
                return


if __name__ == "__main__":
    main()
