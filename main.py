"""
CLI entry point for the Wake-Up Move Alarm.

Examples
--------
  # Ring at 07:30 (waits in the terminal), live webcam challenge in an OpenCV window
  python main.py --time 07:30

  # Ring right now (testing)
  python main.py --now

  # Practice without sound, with a custom routine
  python main.py --now --practice --routine arms_up:2,t_pose:2,squat:3

  # Offline demo / evaluation on a recorded video (no sound), save the annotated result
  python main.py --source data/clips/test/my_morning.mp4 --save output/demo.mp4

While the alarm rings the window cannot be closed and Q/ESC are ignored
(use --dev to allow ESC while developing).
"""

import argparse
import sys
import time
from dataclasses import replace

import cv2

from src.alarm_controller import AlarmController, State
from src.challenge import ChallengeSession
from src.config import load_settings
from src.enhance import prepare_frame
from src.moves import MOVE_LIBRARY, build_move, load_move_overrides
from src.pose_tracker import PoseTracker
from src.video_source import VideoSource
from src.visualizer import AlarmVisualizer

WINDOW = "Wake-Up Move Alarm"


def parse_routine(text: str):
    routine = []
    for item in text.split(","):
        key, _, target = item.strip().partition(":")
        if key not in MOVE_LIBRARY:
            sys.exit(f"Unknown move '{key}'. Available: {', '.join(MOVE_LIBRARY)}")
        routine.append({"move": key, "target": float(target) if target else MOVE_LIBRARY[key].default_target})
    return routine


def show(frame, fullscreen: bool):
    # Re-create the window if the user closed it: closing it does not stop the alarm.
    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(WINDOW, frame)


def run_live(args, settings):
    # persist=False: CLI overrides (--time, --routine...) must not overwrite the app's saved settings
    ctrl = AlarmController(replace(settings, armed=False), app_url="", persist=False)
    if args.now or args.practice:
        ctrl.ring(practice=args.practice)
    else:
        ctrl.arm()
        print(f"[INFO] Alarm armed for {ctrl.next_trigger:%A %d %b %H:%M}. Waiting... (Ctrl+C to cancel)")
        try:
            while ctrl.state != State.RINGING:
                left = ctrl.seconds_to_alarm() or 0
                print(f"\r[INFO] Ringing in {int(left // 3600):02d}:{int(left % 3600 // 60):02d}:{int(left % 60):02d}  ",
                      end="", flush=True)
                time.sleep(1)
        except KeyboardInterrupt:
            print("\n[INFO] Cancelled before ringing.")
            ctrl.shutdown()
            return
        print("\n[ALARM] Wake up! Do your moves in front of the camera.")

    print("[INFO] Loading pose model...")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    if args.fullscreen:
        cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    vis = None
    while ctrl.state == State.RINGING:
        vis, snap = ctrl.step()
        if vis is not None:
            show(vis, args.fullscreen)
        elif ctrl.camera_error:
            print(f"\r[WARN] {ctrl.camera_error}", end="", flush=True)
            if ctrl.emergency_code:
                code = input(f"\n[EMERGENCY] Camera is broken. Type this code to stop the alarm: {ctrl.emergency_code}\n> ")
                ctrl.emergency_stop(code)
            time.sleep(0.5)
        key = cv2.waitKey(1) & 0xFF
        if key == 27 and (args.dev or args.practice):
            ctrl.stop_practice() if args.practice else ctrl.shutdown()
            break

    if ctrl.state == State.DONE and ctrl.last_snapshot and ctrl.last_snapshot.done:
        res = ctrl.last_result
        print(f"\n[DONE] Good morning! Solved in {res['duration_s']}s "
              f"({res['absence_resets']} absence reset(s)).")
        for key, dur in res["steps"]:
            print(f"   - {MOVE_LIBRARY[key].name:<16} {dur}s")
        # leave the success screen up for a moment
        if vis is not None:
            show(vis, args.fullscreen)
            cv2.waitKey(2500)
    ctrl.shutdown()
    cv2.destroyAllWindows()


def run_video(args, settings):
    """Run the challenge on a recorded video: demo, debugging and evaluation (no sound)."""
    overrides = load_move_overrides()
    steps = [(build_move(r["move"], overrides), float(r["target"])) for r in settings.routine]
    session = ChallengeSession(steps, absence_reset_s=settings.absence_reset_s, strict=settings.strict_mode)
    tracker = PoseTracker(model_name=settings.model, imgsz=settings.imgsz)
    vis_engine = AlarmVisualizer(mirror=False)
    src = VideoSource(args.source)
    if not src.open():
        sys.exit(f"Cannot open video {args.source}")
    writer = None
    print(f"[INFO] {args.source}: {src.frame_count} frames @ {src.fps:.1f} FPS")
    snap = None
    while True:
        ok, frame, t = src.read()
        if not ok:
            break
        frame, boosted = prepare_frame(frame, settings.low_light_boost)
        track = tracker.update(frame, t)
        snap = session.update(track.target, t)
        vis = vis_engine.render(frame, track, snap, ringing=False, title="VIDEO ANALYSIS", t=t,
                                fps=1000.0 / max(track.infer_ms, 1e-3), badge="LOW-LIGHT BOOST" if boosted else "")
        if args.save:
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), src.fps, (w, h))
            writer.write(vis)
        if not args.headless:
            cv2.imshow(WINDOW, vis)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    src.release()
    if writer is not None:
        writer.release()
        print(f"[INFO] Annotated video saved to {args.save}")
    cv2.destroyAllWindows()
    if snap is not None:
        print(f"[RESULT] Routine {'COMPLETED' if snap.done else 'NOT completed'} "
              f"- {sum(s.status == 'done' for s in snap.steps)}/{len(snap.steps)} moves, {snap.elapsed_s:.1f}s")
        for k, d in session.step_durations():
            print(f"   - {MOVE_LIBRARY[k].name:<16} {'-' if d is None else f'{d:.1f}s'}")


def main():
    ap = argparse.ArgumentParser(description="Alarm that only stops after you perform your wake-up moves.")
    ap.add_argument("--time", help="Alarm time HH:MM (default: value in configs/alarm_settings.json)")
    ap.add_argument("--now", action="store_true", help="Ring immediately")
    ap.add_argument("--practice", action="store_true", help="Run the challenge now, without sound")
    ap.add_argument("--source", help="Run on a video file instead of the webcam (offline demo/evaluation)")
    ap.add_argument("--camera", type=int, help="Webcam index")
    ap.add_argument("--sound", help="Alarm song (mp3/wav)")
    ap.add_argument("--routine", help="Comma list move[:target], e.g. arms_up:2,squat:3. "
                                      f"Moves: {', '.join(MOVE_LIBRARY)}")
    ap.add_argument("--model", help="Pose model, e.g. yolo11n-pose.pt / yolo11s-pose.pt")
    ap.add_argument("--save", help="(with --source) save the annotated video")
    ap.add_argument("--headless", action="store_true", help="(with --source) no window")
    ap.add_argument("--fullscreen", action="store_true", help="Full-screen challenge window")
    ap.add_argument("--dev", action="store_true", help="Allow ESC to quit while ringing")
    args = ap.parse_args()

    settings = load_settings()
    changes = {}
    if args.time:
        changes["alarm_time"] = args.time
        changes["weekdays"] = []  # one-shot when given on the command line
    if args.camera is not None:
        changes["camera_index"] = args.camera
    if args.sound:
        changes["sound_path"] = args.sound
    if args.routine:
        changes["routine"] = parse_routine(args.routine)
    if args.model:
        changes["model"] = args.model
    settings = replace(settings, **changes).validate()

    if args.source:
        run_video(args, settings)
    else:
        run_live(args, settings)


if __name__ == "__main__":
    main()
