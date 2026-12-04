<!-- ═══════════════════════════ HEADER ═══════════════════════════ -->
<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:ffb347,50:ff6a3d,100:ff3d77&height=200&section=header&text=Wake-Up%20Move%20Alarm&fontSize=42&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Landmark%20Tracking%20%E2%80%A2%20No%20snooze%2C%20just%20moves&descAlignY=58&descSize=18" alt="Wake-Up Move Alarm" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/YOLO11-Pose-111F68?logo=yolo&logoColor=white" />
  <img src="https://img.shields.io/badge/Tracker-ByteTrack-ff6f00" />
  <img src="https://img.shields.io/badge/OpenCV-5.x-5C3EE8?logo=opencv&logoColor=white" />
  <img src="https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/tests-pytest-0A9EDC?logo=pytest&logoColor=white" />
  <img src="https://img.shields.io/badge/status-in%20development-yellow" />
</p>

<p align="center">
  <a href="#-features">Features</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-moves">Moves</a> •
  <a href="#-quick-start">Quick start</a> •
  <a href="#-evaluation">Evaluation</a> •
  <a href="#-project-structure">Structure</a>
</p>

---

## 📌 About

You can turn off a normal alarm without really waking up. Math puzzles and QR codes can be solved from bed.
This alarm **keeps playing your song until the webcam has seen you stand up and do 5 moves**, one after the other:
arms up, T-pose, overhead presses, side bends and squats, for example.

The moves are recognised live by **tracking the body landmarks** (YOLO11-Pose + ByteTrack) and analysing joint angles **over time**:
how long a posture is held, and up → down → up cycles for repetitions.

> Semester project, *Visual Tracking & Intelligent Applications*, **Landmark Tracking** axis (free subject).
> Phase 1 scoping document: [`docs/PHASE1_CADRAGE.md`](docs/PHASE1_CADRAGE.md).

---

## ✨ Features

| | Feature | Status |
|---|---|:---:|
| ⏰ | Alarm time and repeat days, **your own song** (MP3/WAV upload), looping, with a volume ramp | ✅ |
| 🦴 | 17-keypoint pose estimation on the live webcam feed (YOLO11-Pose) | ✅ |
| 🎯 | Person tracking with persistent IDs (ByteTrack). The challenge **locks onto the sleeper** and ignores anyone else | ✅ |
| 〰️ | Temporal smoothing of landmarks (EMA) and phase debouncing | ✅ |
| 🏋️ | 7 moves: 3 timed holds and 4 counted repetitions, with live coaching hints | ✅ |
| ✅ | Step-by-step validation: checklist, progress bar, rep counter | ✅ |
| 🚪 | Anti-cheat: leaving the camera resets the current move (strict mode restarts the whole routine) | ✅ |
| 🔀 | Optional random move order every morning | ✅ |
| 🔕 | No snooze, no stop button. Closing the window or refreshing the page does not stop it | ✅ |
| 🆘 | Emergency code if the camera is broken, so a hardware failure can't leave it ringing forever | ✅ |
| 🧵 | Background scheduler: rings and re-opens the page even if the browser tab is closed | ✅ |
| 📊 | Wake-up history (time to wake up, per-move timings) | ✅ |
| 🎞️ | Video mode: run the challenge on a recorded clip (demo, unseen-video test) | ✅ |
| 🎓 | **Teach your own moves by demonstration** (few-shot, no training): key-pose learning, auto-calibrated thresholds | ✅ |
| 🌙 | Low-light boost (adaptive gamma + CLAHE) for dark bedrooms: +10–20 % visible keypoints on dark frames | ✅ |
| 〽️ | One Euro filter, hold hysteresis, squats without visible feet, live feedback (green skeleton, +1 pop-ups, chimes) | ✅ |
| 📏 | Evaluation tool: per-move precision/recall/F1, rep-count MAE, tracking stats, model comparison | ✅ |

---

## 🧠 Architecture

```mermaid
flowchart LR
    A[🎥 Webcam / video] --> B[YOLO11-Pose<br/>17 keypoints]
    B --> C[ByteTrack<br/>persistent IDs]
    C --> D[Sleeper lock<br/>+ EMA smoothing]
    D --> E[Move rules<br/>angles · distances]
    E --> F[Hold timer /<br/>rep state machine]
    F --> G[Challenge session<br/>5 steps · absences]
    G -->|all done| H[🔕 stop song<br/>+ history]
    I[⏰ Scheduler] -->|alarm time| J[🎵 Looping song] --> G
    G --> K[🖥️ Streamlit / OpenCV overlay]
```

| Module | Role |
|---|---|
| [`src/pose_tracker.py`](src/pose_tracker.py) | YOLO-Pose + ByteTrack, locks onto the sleeper, smooths the landmarks |
| [`src/geometry.py`](src/geometry.py) | Keypoint layout, angles, shoulder-width normalisation |
| [`src/moves.py`](src/moves.py) | Move library: one frame of landmarks → posture OK / phase + hint |
| [`src/challenge.py`](src/challenge.py) | Temporal logic: hold timers, rep counting, step sequence, absence handling |
| [`src/alarm_controller.py`](src/alarm_controller.py) | Alarm state machine (idle → armed → ringing → done), scheduler, history |
| [`src/audio_player.py`](src/audio_player.py) | Looping song with volume ramp (Windows MCI / ffplay / afplay) |
| [`src/visualizer.py`](src/visualizer.py) | Skeleton, checklist, progress bar and hints drawn on the frame |
| [`src/video_source.py`](src/video_source.py) | Webcam or video file with consistent timestamps |
| [`app.py`](app.py) | Streamlit app (setup, countdown, live challenge, history) |
| [`main.py`](main.py) | CLI: OpenCV alarm window, or analysis of a video file |

---

## 🏋️ Moves

| Move | Type | Rule (sw = shoulder width) | Needs |
|---|---|---|---|
| **Arms Up** | hold 2 s | both wrists ≥ 0.25 sw above the nose, elbows above shoulders | upper body |
| **T-Pose** | hold 2 s | elbows ≥ 145°, wrists and elbows level with shoulders, arms reaching out ≥ 0.8 sw | upper body |
| **Hands on Head** | hold 3 s | wrists near the head and above the shoulders, elbows pointing out | upper body |
| **Overhead Press** | 3 reps | `down` (wrists below nose) → `up` (wrists above head, elbows ≥ 140°) → `down` | upper body |
| **Side Bends** | 4 reps | `center` (lean ≤ 7°) → `side` (lean ≥ 15°) → `center`. Torso axis, or the shoulder line if hips are hidden | upper body |
| **Squats** | 3 reps | `up` (knee ≥ 155°) → `down` (knee ≤ 115°) → `up` | full body |
| **Jumping Jacks** | 5 reps | `closed` (feet ≤ 1 sw, hands down) → `open` (feet ≥ 1.4 sw, hands above head) → `closed` | full body |

All thresholds live in [`configs/moves.json`](configs/moves.json), so they can be tuned without touching the code.

### 🎓 Teaching a new move

App → **🎓 Teach a move** (or `python tools/teach_move.py --name "Boxing punches" --kind reps`):

1. **Calibration**: stand normally for 3 s.
2. **Demos**: hold the pose 3 × 3 s, or do the move continuously for 2 × 8 s.
3. **Learning** ([`src/custom_moves.py`](src/custom_moves.py)): each frame becomes a feature vector of 10 body-segment directions + 3 hand positions ([`src/pose_features.py`](src/pose_features.py)).
   * *hold*: template = mean demo pose.
   * *reps*: **2-means clustering** splits the demos into a *start* and a *peak* key position, which reuse the rep state machine (start → peak → start).
   * Only the body parts that change (vs. the neutral pose / between key positions) are required, so an arm move works with the legs out of view.
   * Thresholds are **calibrated from the data**: they accept the demo frames and reject the neutral pose. Teaching fails with a clear message if the move can't be told apart.
4. **Live test**, then **Save** → `configs/custom_moves/<move>.json`. The move appears in the routine (🎓), the CLI and the evaluator.
The rules are left/right symmetric, so a mirrored preview changes nothing.

---

## 🚀 Quick start

```bash
# 1. Environment
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt  # yolo11n-pose.pt downloads automatically on first run

# 2. App: set the time, pick your 5 moves, upload your song, Arm
streamlit run app.py

# 3. CLI: ring now / at a given time in an OpenCV window
python main.py --now
python main.py --time 07:30 --sound data/sounds/my_song.mp3 --fullscreen
python main.py --now --practice --routine arms_up:2,t_pose:2,overhead_press:3,side_bend:4,squat:3

# 4. Run the challenge on a recorded video (unseen-video demo)
python main.py --source data/clips/test/my_morning.mp4 --save output/demo.mp4
```

> 💡 Place the camera so it sees you **standing**, about 2–2.5 m away for full-body moves. Use **Practice (no sound)** in the app to check your framing first.

---

## 📏 Evaluation

```bash
# 1. Record labelled clips (one move per clip, or "none" for negatives)
python tools/record_clips.py --move squat --expected 3 --person p1 --conditions "lamp, pyjama"
python tools/record_clips.py --move none --seconds 15 --conditions "lying in bed"
python tools/record_clips.py --move t_pose --split test --person p3      # unseen test set

# 2. Tune thresholds on dev, then report once on test (optionally comparing models)
python tools/evaluate_moves.py --split dev
python tools/evaluate_moves.py --split test --models yolo11n-pose.pt yolo11s-pose.pt yolov8n-pose.pt
```

The evaluator writes `reports/evaluation_<split>.md` (and `.json`). It contains:

* **per move**: precision, recall and F1 of "move detected". A detector firing on another move or a negative clip is a false positive, which would mean the alarm can be cheated.
* **rep counting**: MAE, exact-count accuracy, ±1 accuracy, time to detect.
* **tracking**: % of frames with the sleeper detected, ID switches, visible keypoints, ms/frame, FPS.

Landmarks are cached in `output/cache/`, so re-evaluating after changing a threshold is instant.

⚠️ Keep `test` clips from a **different day / room / person** and never tune on them.

---

## 📁 Project structure

```text
.
├── app.py                 # Streamlit app
├── main.py                # CLI entry point (live alarm or video analysis)
├── src/                   # Core: pose tracking, moves, challenge logic, alarm, audio, overlays
├── tools/                 # Clip recording & evaluation scripts
├── configs/               # alarm_settings.json (user settings) · moves.json (thresholds)
├── assets/sounds/         # Default alarm sound (generated)
├── docs/                  # Phase 1 scoping document
├── reports/               # Evaluation reports
├── tests/                 # pytest suite (synthetic poses, no camera needed)
├── data/clips/            # (local) labelled dev/test clips + labels.csv
├── data/sounds/           # (local) uploaded songs
└── output/                # (local) wake-up history, landmark cache, annotated videos
```

---

## 🛣️ Roadmap

- [x] YOLO11-Pose + ByteTrack with sleeper locking and landmark smoothing
- [x] 7 rule-based moves (holds and reps) with coaching hints
- [x] Step-by-step challenge, absence reset, strict mode, shuffle
- [x] Looping user song with volume ramp, no snooze, emergency code
- [x] Streamlit app + CLI + background scheduler + history
- [x] Evaluation and model-comparison tool
- [ ] Record the dev/test clip dataset (matrix of light / distance / clothes / people)
- [ ] Tune thresholds on dev and publish `reports/evaluation_test.md`
- [ ] Demo video on an unseen clip
- [ ] (Perspective) learned move classifier on landmark windows

---

## 🧪 Tests

```bash
pytest tests/
```

---

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:ff3d77,50:ff6a3d,100:ffb347&height=100&section=footer" />
</p>
