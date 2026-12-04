"""
Streamlit interface for the Wake-Up Move Alarm.

  Setup   -- alarm time & days, routine of 5 moves, alarm song upload, camera,
             wake-up history.
  Armed   -- countdown; a background thread rings even if this tab is closed
             (and re-opens the browser on this page).
  Ringing -- live camera feed with the tracked skeleton, step-by-step checklist,
             coaching hints. No stop / snooze button: only the moves stop it.
  Done    -- "good morning" summary with per-move timings.

Run:  streamlit run app.py
"""

import os
import time
from dataclasses import replace
from datetime import time as dtime

import pandas as pd
import streamlit as st

from src.alarm_controller import HISTORY_PATH, AlarmController, State
from src.config import WEEKDAYS, AlarmSettings, load_settings, save_settings
from src.challenge import ChallengeSession
from src.custom_moves import custom_keys, delete_custom, make_move_class, save_spec
from src.enhance import prepare_frame
from src.moves import MOVE_LIBRARY
from src.pose_features import GROUP_LABELS
from src.teacher import MoveTeacher
from src.video_source import VideoSource

SOUNDS_DIR = "data/sounds"
POSE_MODELS = ["yolo11n-pose.pt", "yolo11s-pose.pt", "yolov8n-pose.pt", "yolov8s-pose.pt"]
N_STEPS = 5

st.set_page_config(page_title="Wake-Up Move Alarm", page_icon="⏰", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1300px;}
.hero {font-size: 2.3rem; font-weight: 800; margin-bottom: 0;
       background: linear-gradient(90deg,#ffb347,#ff6a3d,#ff3d77); -webkit-background-clip: text; color: transparent;}
.sub {color:#a9abc3; margin-top: -.2rem;}
.card {background:#1b1d33; border:1px solid #2c2f4f; border-radius:14px; padding:1rem 1.2rem; margin-bottom:.8rem;}
.big-time {font-size:3.4rem; font-weight:800; line-height:1; color:#ffb347;}
.muted {color:#8d90ad; font-size:.9rem;}
.step {display:flex; align-items:center; gap:.7rem; padding:.55rem .7rem; border-radius:10px; margin-bottom:.35rem; background:#1b1d33;}
.step.done {background:#16351f; color:#7be08f;}
.step.active {background:#3a2414; border:1px solid #ff8a3d;}
.step.pending {color:#7c7f9c;}
.dot {width:1.6rem; height:1.6rem; border-radius:50%; display:flex; align-items:center; justify-content:center; font-weight:700; background:#2c2f4f;}
.step.done .dot {background:#2f9e4a; color:#0e1a12;}
.step.active .dot {background:#ff8a3d; color:#1a0f08;}
.hint {font-size:1.25rem; font-weight:700; color:#ffd23d; padding:.6rem .8rem; border-radius:10px; background:#2a2610;}
.ring {animation: blink 1s steps(2, start) infinite; color:#ff4b4b; font-weight:800; font-size:1.6rem;}
@keyframes blink {to {visibility:hidden;}}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_controller() -> AlarmController:
    """One controller per server process: survives page reloads and keeps ringing if the tab is closed."""
    return AlarmController(load_settings())


ctrl = get_controller()


def fmt_left(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def steps_html(snap) -> str:
    rows = []
    for i, s in enumerate(snap.steps):
        mark = "✓" if s.status == "done" else str(i + 1)
        extra = f" — <b>{s.detail}</b>" if s.status == "active" else ""
        rows.append(f'<div class="step {s.status}"><div class="dot">{mark}</div>'
                    f'<div><b>{s.name}</b> <span class="muted">({s.target_text})</span>{extra}</div></div>')
    return "".join(rows)


# ═══════════════════════════════════════════════════════════════ RINGING
def release_teacher():
    t = st.session_state.pop("teacher", None)
    if t is not None:
        t.source.release()
    st.session_state.pop("tsession", None)


def ringing_view():
    release_teacher()  # free the camera if a teaching session was open
    practice = ctrl.practice
    st.markdown('<p class="hero">⏰ Wake-Up Challenge</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub">Practice mode — no sound</p>' if practice else
                '<p class="ring">🔔 ALARM RINGING — do your moves to stop it</p>', unsafe_allow_html=True)

    # Browser audio only if the machine has no native audio backend
    if not practice and ctrl.player is not None and ctrl.player.backend == "none":
        with open(ctrl.player.path, "rb") as f:
            st.audio(f.read(), autoplay=True, loop=True)

    left, right = st.columns([2.6, 1])
    frame_ph = left.empty()
    with right:
        hint_ph = st.empty()
        steps_ph = st.empty()
        info_ph = st.empty()
        if practice:
            st.button("⏹ Stop practice", on_click=ctrl.stop_practice, width="stretch")
        if ctrl.emergency_code:
            st.error("The camera is not working. Type this code to stop the alarm:")
            st.code(ctrl.emergency_code)
            typed = st.text_input("Emergency code", key="emergency")
            if typed and not ctrl.emergency_stop(typed):
                st.warning("Wrong code.")

    frame_ph.info("Starting camera and pose model…")
    had_code = ctrl.emergency_code is not None
    last_key = None
    while ctrl.state == State.RINGING:
        vis, snap = ctrl.step()
        if vis is not None:
            # JPEG: ~5x smaller than PNG to encode and send, so the feed keeps up with the camera
            frame_ph.image(vis, channels="BGR", width="stretch", output_format="JPEG")
        elif ctrl.camera_error:
            frame_ph.error(f"📷 {ctrl.camera_error} — retrying…")
            if ctrl.emergency_code and not had_code:
                break  # rerun once to show the emergency form
            time.sleep(0.5)
        if snap is not None:
            key = (snap.index, snap.hint, tuple(round(s.progress, 2) for s in snap.steps), snap.absence_resets)
            if key != last_key:
                last_key = key
                hint_ph.markdown(f'<div class="hint">{snap.hint}</div>', unsafe_allow_html=True)
                steps_ph.markdown(steps_html(snap), unsafe_allow_html=True)
                info_ph.caption(f"⏱ {snap.elapsed_s:.0f}s · left the camera {snap.absence_resets}× "
                                f"{'· ' + snap.message if snap.message else ''}")
    st.rerun()


# ═══════════════════════════════════════════════════════════════ DONE
def done_view():
    res = ctrl.last_result or {}
    st.balloons()
    st.markdown('<p class="hero">☀️ Good morning!</p>', unsafe_allow_html=True)
    if res.get("practice"):
        st.markdown('<p class="sub">Practice finished.</p>', unsafe_allow_html=True)
    elif not res.get("solved"):
        st.warning("Alarm stopped with the emergency code (camera failure).")
    c1, c2, c3 = st.columns(3)
    c1.metric("Time to wake up", f"{res.get('duration_s', 0):.0f} s")
    c2.metric("Moves done", sum(d is not None for _, d in res.get("steps", [])))
    c3.metric("Left the camera", res.get("absence_resets", 0))
    if res.get("steps"):
        st.dataframe(pd.DataFrame(
            [{"Move": MOVE_LIBRARY[k].name, "Seconds": d} for k, d in res["steps"]]), hide_index=True)
    if ctrl.next_trigger:
        st.info(f"Next alarm: **{ctrl.next_trigger:%A %d %b, %H:%M}**")
    st.button("OK", type="primary", on_click=ctrl.acknowledge)


# ═══════════════════════════════════════════════════════════════ SETUP
def routine_editor(s: AlarmSettings):
    keys = list(MOVE_LIBRARY)
    routine = list(s.routine)[:N_STEPS]
    while len(routine) < N_STEPS:
        routine.append({"move": keys[len(routine) % len(keys)], "target": None})
    new = []
    for i, step in enumerate(routine):
        c1, c2 = st.columns([2.2, 1])
        key = c1.selectbox(f"Move {i + 1}", keys, index=keys.index(step["move"]),
                           format_func=lambda k: MOVE_LIBRARY[k].name
                           + ("  🎓" if getattr(MOVE_LIBRARY[k], "taught", False) else "")
                           + ("  🦵 full body" if MOVE_LIBRARY[k].full_body else ""),
                           key=f"mv{i}")
        cls = MOVE_LIBRARY[key]
        default = step["target"] if step["move"] == key and step.get("target") else cls.default_target
        if cls.kind == "hold":
            target = c2.number_input("Hold (s)", 1.0, 30.0, float(default), 0.5, key=f"tg{i}_{key}")
        else:
            target = c2.number_input("Reps", 1, 30, int(default), 1, key=f"tg{i}_{key}")
        c1.caption(cls.instruction)
        new.append({"move": key, "target": target})
    if any(MOVE_LIBRARY[r["move"]].full_body for r in new):
        st.info("🦵 Squats / jumping jacks need your whole body in view: put the camera ~2.5 m away.")
    shuffle = st.toggle("Shuffle the order every morning", s.shuffle_routine)
    strict = st.toggle("Strict mode — leaving the camera restarts the whole routine", s.strict_mode)
    absence = st.slider("Seconds you may leave the camera before progress is lost", 3, 60, int(s.absence_reset_s))
    return {"routine": new, "shuffle_routine": shuffle, "strict_mode": strict, "absence_reset_s": float(absence)}


def sound_editor(s: AlarmSettings):
    up = st.file_uploader("Upload your alarm song", type=["mp3", "wav"])
    path = s.sound_path
    if up is not None:
        os.makedirs(SOUNDS_DIR, exist_ok=True)
        path = os.path.join(SOUNDS_DIR, os.path.basename(up.name))
        if not os.path.exists(path) or os.path.getsize(path) != up.size:
            with open(path, "wb") as f:
                f.write(up.getbuffer())
    existing = sorted(f for f in os.listdir(SOUNDS_DIR)) if os.path.isdir(SOUNDS_DIR) else []
    options = [""] + [os.path.join(SOUNDS_DIR, f) for f in existing]
    if path and path not in options:
        options.append(path)
    path = st.selectbox("Alarm sound", options, index=options.index(path) if path in options else 0,
                        format_func=lambda p: "🔔 Default beep" if not p else "🎵 " + os.path.basename(p))
    if path and os.path.exists(path):
        st.audio(path)
    ramp = st.slider("Volume ramp (seconds from 30 % to 100 %)", 0, 120, int(s.volume_ramp_s))
    return {"sound_path": path, "volume_ramp_s": float(ramp)}


def camera_editor(s: AlarmSettings):
    c1, c2 = st.columns(2)
    cam = c1.number_input("Camera index", 0, 9, int(s.camera_index))
    mirror = c2.toggle("Mirror preview (selfie view)", s.mirror)
    model = c1.selectbox("Pose model", POSE_MODELS, index=POSE_MODELS.index(s.model) if s.model in POSE_MODELS else 0,
                         help="n = fastest (CPU friendly), s = more accurate. Benchmarked in reports/.")
    imgsz = c2.select_slider("Inference size", [320, 480, 640, 960], value=s.imgsz)
    browser = st.toggle("Open this page automatically when the alarm rings", s.open_browser_on_ring)
    chimes = st.toggle("Chime on every rep / finished move", s.feedback_sounds)
    boost = st.toggle("Low-light boost (brighten a dark room before detection)", s.low_light_boost)
    st.caption("Use **Practice** to check your framing. The skeleton turns **green** when the posture is right, "
               "**white** when you're visible but not there yet, **orange** when a needed body part is out of view. "
               "Big dots = joints the current move uses.")
    return {"camera_index": int(cam), "mirror": mirror, "model": model, "imgsz": int(imgsz),
            "open_browser_on_ring": browser, "feedback_sounds": chimes, "low_light_boost": boost}


def history_view():
    if not os.path.exists(HISTORY_PATH):
        st.caption("No mornings recorded yet.")
        return
    df = pd.read_csv(HISTORY_PATH)
    if df.empty:
        st.caption("No mornings recorded yet.")
        return
    df["rang_at"] = pd.to_datetime(df["rang_at"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Mornings", len(df))
    c2.metric("Avg. time to wake up", f"{df['duration_s'].mean():.0f} s")
    c3.metric("Best", f"{df['duration_s'].min():.0f} s")
    st.line_chart(df.set_index("rang_at")["duration_s"], height=200)
    st.dataframe(df.sort_values("rang_at", ascending=False), hide_index=True)


# ═══════════════════════════════════════════════════════════════ TEACH
def teach_tab():
    st.markdown("Show the camera a new move a few times and it learns to recognise it. "
                "Taught moves appear in the routine with a 🎓.")
    if msg := st.session_state.pop("teach_msg", None):
        st.success(msg)
    with st.form("teach_form", border=False):
        name = st.text_input("Name of the move", placeholder="e.g. Boxing punches, Touch toes, Superman")
        kind = st.radio("Type", ["hold", "reps"], horizontal=True,
                        format_func=lambda k: "🧍 Hold a pose" if k == "hold" else "🔁 Repetitions")
        st.caption("**Hold**: you'll hold the pose 3 × 3 s. **Repetitions**: you'll do the move "
                   "continuously for 2 × 8 s; the app finds the start and peak positions itself. "
                   "Both start with 3 s in your normal position (calibration). Upper body only is fine - e.g. sitting up in bed.")
        go = st.form_submit_button("🎥 Start teaching", type="primary")
    if go:
        if not name.strip():
            st.warning("Give the move a name first.")
        else:
            st.session_state.teach = {"name": name.strip(), "kind": kind}
            st.rerun()
    keys = custom_keys()
    if keys:
        st.markdown("**Your taught moves**")
        for k in keys:
            m = MOVE_LIBRARY[k]
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"🎓 **{m.name}** · {'hold' if m.kind == 'hold' else 'reps'} · "
                        f"uses: {', '.join(GROUP_LABELS[i] for i in m.spec['relevant'])}")
            c2.button("🗑", key=f"del_{k}", on_click=delete_custom, args=(k,), help="Delete this move")


def _end_teach(msg=None):
    release_teacher()
    st.session_state.pop("teach", None)
    if msg:
        st.session_state.teach_msg = msg


def _redo_teach():
    release_teacher()


def _save_taught():
    t = st.session_state.get("teacher")
    if t is not None and t.spec is not None:
        save_spec(t.spec)
        _end_teach(f"Saved '{t.spec['name']}'. Pick it in the 🏋️ Routine tab.")


def teach_view():
    cfg = st.session_state.teach
    s = ctrl.settings
    if "teacher" not in st.session_state:
        st.session_state.teacher = MoveTeacher(cfg["name"], cfg["kind"], ctrl._get_tracker(),
                                               VideoSource(s.camera_index), mirror=s.mirror,
                                               low_light_boost=s.low_light_boost)
    teacher: MoveTeacher = st.session_state.teacher
    st.markdown(f'<p class="hero">🎓 Teaching: {cfg["name"]}</p>', unsafe_allow_html=True)

    left, right = st.columns([2.6, 1])
    frame_ph = left.empty()

    if not teacher.finished:
        with right:
            step2 = ("2. **Hold the pose** – 3 times" if cfg["kind"] == "hold" else
                     "2. **Do the move again and again** – 2 sessions")
            st.markdown("1. **Stay in your normal position** (calibration)  \n" + step2 +
                        "\n\nEach step starts with a 3-second countdown.")
            st.button("✖ Cancel", on_click=_end_teach, width="stretch")
        frame_ph.info("Starting camera…")
        while not teacher.finished:
            if ctrl.state == State.RINGING:
                release_teacher()
                break
            img, _ = teacher.step()
            if img is not None:
                frame_ph.image(img, channels="BGR", width="stretch", output_format="JPEG")
            elif teacher.camera_error:
                frame_ph.error("📷 Camera unavailable – check that no other app is using it.")
                time.sleep(0.5)
        st.rerun()

    if teacher.error:
        frame_ph.empty()
        st.error(f"I couldn't learn this move: {teacher.error}")
        c1, c2 = st.columns(2)
        c1.button("🔁 Try again", on_click=_redo_teach, type="primary", width="stretch")
        c2.button("✖ Cancel", on_click=_end_teach, width="stretch")
        return

    spec = teacher.spec
    move_cls = make_move_class(spec)
    target = spec["default_target"]
    with right:
        st.success("Learnt! Now **test it** live, then save.")
        st.markdown(f"**Type:** {'hold ' + str(target) + ' s' if spec['kind'] == 'hold' else str(int(target)) + ' reps'}")
        st.markdown("**Body parts it watches:** " + ", ".join(GROUP_LABELS[i] for i in spec["relevant"]))
        if spec["kind"] == "reps":
            st.markdown(f"**Reps counted in your demos:** {spec['demo_reps_counted']}")
        if spec.get("full_body"):
            st.info("🦵 This move needs your legs in view.")
        st.button("💾 Save move", on_click=_save_taught, type="primary", width="stretch")
        c1, c2 = st.columns(2)
        c1.button("🔁 Redo", on_click=_redo_teach, width="stretch")
        c2.button("✖ Discard", on_click=_end_teach, width="stretch")
        hint_ph = st.empty()

    # live test: the taught move inside a one-step challenge, restarted after each success
    while True:
        if ctrl.state == State.RINGING:
            release_teacher()
            st.rerun()
        sess = st.session_state.get("tsession")
        if sess is None or (sess.done and sess._last_t - sess.finished_at > 1.5):
            sess = st.session_state.tsession = ChallengeSession([(move_cls(), target)], absence_reset_s=1e9)
        ok, frame, t = teacher.source.read()
        if not ok:
            frame_ph.error("📷 Camera unavailable")
            time.sleep(0.5)
            continue
        frame, boosted = prepare_frame(frame, s.low_light_boost)
        track = teacher.tracker.update(frame, t)
        snap = sess.update(track.target, t)
        img = teacher.vis.render(frame, track, snap, ringing=False, title=f"TEST: {spec['name'].upper()}", t=t,
                                 badge="LOW-LIGHT BOOST" if boosted else "")
        frame_ph.image(img, channels="BGR", width="stretch", output_format="JPEG")
        hint_ph.markdown(f'<div class="hint">{snap.hint}</div>', unsafe_allow_html=True)


def setup_view():
    s = ctrl.settings
    st.markdown('<p class="hero">⏰ Wake-Up Move Alarm</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub">The alarm only stops once the camera has seen you do your 5 moves.</p>',
                unsafe_allow_html=True)

    left, right = st.columns([1, 1.6], gap="large")
    with left:
        h, m = (int(x) for x in s.alarm_time.split(":"))
        t = st.time_input("Alarm time", dtime(h, m), step=60)
        days = st.pills("Repeat on", list(range(7)), selection_mode="multi", default=s.weekdays,
                        format_func=lambda d: WEEKDAYS[d])
        st.caption("No day selected = rings once.")
    with right:
        tabs = st.tabs(["🏋️ Routine", "🎓 Teach a move", "🎵 Sound", "📷 Camera", "📊 History"])
        with tabs[0]:
            changes = routine_editor(s)
        with tabs[1]:
            teach_tab()
        with tabs[2]:
            changes |= sound_editor(s)
        with tabs[3]:
            changes |= camera_editor(s)
        with tabs[4]:
            history_view()

    new = replace(s, alarm_time=f"{t.hour:02d}:{t.minute:02d}", weekdays=list(days or []), **changes).validate()
    if new != s:  # auto-save every change
        save_settings(new)
        ctrl.update_settings(new)
        s = new

    with left:
        st.markdown("---")
        status = st.empty()
        b1, b2 = st.columns(2)
        if ctrl.state == State.ARMED:
            b1.button("🔕 Disarm", on_click=ctrl.disarm, width="stretch")
        else:
            b1.button("🔔 Arm alarm", type="primary", on_click=ctrl.arm, width="stretch")
        b2.button("🧘 Practice (no sound)", on_click=ctrl.ring, kwargs={"practice": True}, width="stretch")
        st.button("⚡ Ring now (test)", on_click=ctrl.ring, width="stretch")

    if ctrl.state == State.ARMED and ctrl.next_trigger:
        # live countdown; the scheduler thread flips the state to RINGING
        while ctrl.state == State.ARMED:
            status.markdown(
                f'<div class="card"><div class="muted">Next alarm · {ctrl.next_trigger:%A %d %b}</div>'
                f'<div class="big-time">{ctrl.next_trigger:%H:%M}</div>'
                f'<div class="muted">rings in {fmt_left(ctrl.seconds_to_alarm() or 0)}</div></div>',
                unsafe_allow_html=True)
            time.sleep(1)
        st.rerun()
    else:
        status.markdown('<div class="card"><div class="muted">Alarm is off</div>'
                        f'<div class="big-time" style="color:#5d6080">{s.alarm_time}</div></div>',
                        unsafe_allow_html=True)


if ctrl.state == State.RINGING:
    ringing_view()
elif ctrl.state == State.DONE:
    done_view()
elif st.session_state.get("teach"):
    teach_view()
else:
    setup_view()
