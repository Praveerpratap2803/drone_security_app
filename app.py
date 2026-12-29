"""The web app. It shows a saved run, analyses uploaded videos and answers questions about both.

Pages:
    Tested video: the dashboard for the run saved in the results folder.
    Upload your video: analyses a visitor's clip, then shows the same dashboard for it.

Run it with: streamlit run app.py
"""
import io, json, re, shutil, sqlite3, tempfile, time, zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

import agent_core as core
import vision
from ask import answer, answer_with_ai, summarise

st.set_page_config(page_title="Drone Security Analyst", page_icon="🛰️", layout="wide")
HERE = Path(__file__).parent
BADGE = {"high": ":red-badge[High]", "medium": ":orange-badge[Medium]", "low": ":blue-badge[Low]"}
BOX = {"person": "#ff4d4d", "car": "#4da6ff", "truck": "#ffb84d", "van": "#ffb84d", "bus": "#ffb84d"}

# ---------------- loading results ----------------
class Results(core.Index):
    """Opens a finished database without changing it."""
    def __init__(self, folder):
        """Open the run in read-only mode and load its summary and run details.

        Args:
            folder: A run folder that contains agent.db.
        """
        self.folder = Path(folder)
        self.db = sqlite3.connect(f"file:{self.folder / 'agent.db'}?mode=ro", uri=True, check_same_thread=False)
        read = lambda name: json.loads((self.folder / name).read_text(encoding="utf-8")) if (self.folder / name).exists() else {}
        self.info, self.run = read("summary.json"), read("run_info.json")

def saved_runs():
    """Return every run inside the results folder, newest first, as {label: folder}."""
    runs = {}
    for db in sorted((HERE / "results").rglob("agent.db"), key=lambda f: f.parent.name, reverse=True):
        folder, clips = db.parent, []
        try:
            info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
            clips = [p["clip"] for p in info.get("patrols", [])]
        except (OSError, ValueError, KeyError):
            pass                                        # an older run without details still opens
        label = f"{', '.join(clips) or 'Video'} · {folder.name.removeprefix('run_').replace('_', ' ')}"
        runs[label if label not in runs else f"{label} ({len(runs) + 1})"] = folder
    return runs

@st.cache_data(show_spinner=False, max_entries=5)
def zip_run(folder, name):
    """Pack an uploaded video's results into a zip that opens in the Tested video tab.

    Args:
        folder: The temporary folder with the results.
        name: The run folder's name inside the zip.
    """
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(Path(folder).rglob("*")):
            if f.is_file() and f.suffix in {".db", ".json", ".jpg"}:
                z.write(f, f"{name}/{f.relative_to(folder).as_posix()}")
    return buf.getvalue()

# ---------------- limits, to protect the free API quota ----------------
OTHER = "Other (type it)"
MAX_FRAMES, MAX_SECONDS, UPLOADS_A_DAY, UPLOADS_EACH, QUESTIONS_A_DAY = 15, 120, 20, 3, 60

@st.cache_resource
def counters():
    """Return the usage counts shared by all visitors. They reset when the app restarts."""
    return {}

def used(kind):
    """Return how many times something was used today.

    Args:
        kind: 'upload' or 'question'.
    """
    return counters().get((datetime.now().date(), kind), 0)

def count(kind):
    """Add one to today's count.

    Args:
        kind: 'upload' or 'question'.
    """
    c = counters(); key = (datetime.now().date(), kind); c[key] = c.get(key, 0) + 1

def picture(res, frame_id, only=None):
    """Open a frame and draw boxes around its objects.

    Args:
        res: The opened run (Results).
        frame_id: The frame's number.
        only: Draw just this object ID, or all objects if None.
    """
    f = res.df("SELECT * FROM frames WHERE frame_id=?", (int(frame_id),)).iloc[0]
    path = res.folder / f.image
    if not f.image or not path.exists():
        return None
    img = Image.open(path).convert("RGB"); pen = ImageDraw.Draw(img); w, h = img.size
    for o in res.df("SELECT * FROM objects WHERE frame_id=?", (int(frame_id),)).itertuples():
        box = json.loads(o.box) if o.box else None
        if box and (only is None or o.entity_id == only):
            xy = [box[0] * w / 1000, box[1] * h / 1000, box[2] * w / 1000, box[3] * h / 1000]
            c = BOX.get(o.type, "#66ff99"); pen.rectangle(xy, outline=c, width=max(2, w // 450))
            pen.text((xy[0] + 2, max(0, xy[1] - 12)), o.entity_id, fill=c)
    return img

def show_picture(img):
    """Show a frame, or a short note if its picture is missing."""
    if img:
        st.image(img)
    else:
        st.caption("No picture was saved for this frame.")

def alert_card(a):
    """Show one alert: its level, what happened and what to do."""
    with st.container(border=True):
        st.markdown(f"{BADGE[a.severity]} **{a.message}**")
        st.write(a.recommendation)

# ---------------- pages ----------------
def go_to(tab, frame_id):
    """Used by the alert buttons: clear the search and open that frame."""
    st.session_state.update({f"{tab}_words": "", f"{tab}_kind": "", f"{tab}_frame": frame_id})

def results_page(res, tab):
    """Show the full dashboard for one video: summary, questions, frames, alerts and log.

    Args:
        res: The opened run (Results).
        tab: 'demo' or 'mine'. It keeps the two tabs' searches and frames separate.
    """
    k = lambda name: f"{tab}_{name}"                  # each tab keeps its own search and frame
    if st.session_state.get(k("run")) != str(res.folder):      # a different run: start fresh
        st.session_state.update({k("run"): str(res.folder), k("words"): "", k("kind"): "", k("chat"): []}); st.session_state.pop(k("frame"), None)
    if res.info.get("overall"):
        st.subheader("AI summary")
        st.write(res.info["overall"])
    ask_section(res, tab)
    st.divider()
    st.subheader("Dashboard")
    n = lambda sql: int(res.df(sql).iloc[0, 0])
    count_of = lambda k, word: f"{k} {word}{'' if k == 1 else 's'}"
    st.caption(" · ".join([count_of(n("SELECT COUNT(*) FROM frames"), "frame"), "about " + count_of(n("SELECT COUNT(DISTINCT entity_id) FROM objects"), "object"),
                          count_of(n("SELECT COUNT(*) FROM alerts"), "alert"), "telemetry is simulated"]))
    left, right = st.columns([3, 2], gap="large")
    with left:
        c = st.columns([3, 1])
        words = c[0].text_input("Search frames", placeholder="red jacket, or a time such as 09:00", key=k("words")).strip()
        kinds = [""] + res.df("SELECT DISTINCT type FROM objects ORDER BY type").type.tolist()
        kind = c[1].selectbox("Object", kinds, format_func=lambda v: v.title() or "All", key=k("kind"))
        clock = re.fullmatch(r"(\d{1,2}):(\d{2})", words)
        when = f"{int(clock[1]):02d}:{clock[2]}" if clock else None
        ids = res.search(type=kind or None, start=when, end=when, text=None if clock else words or None, limit=5000).frame_id.drop_duplicates().tolist()
        if not ids:
            st.info("No frames match. Try another word or time.")
        else:
            if st.session_state.get(k("frame")) not in ids:
                st.session_state[k("frame")] = ids[0]
            times = dict(res.df("SELECT frame_id, substr(ts,12,8) t FROM frames").itertuples(index=False))
            if len(ids) > 1:
                st.select_slider(f"{len(ids)} frames", ids, key=k("frame"), format_func=lambda i: times[i])
            f = res.df("SELECT * FROM frames WHERE frame_id=?", (int(st.session_state[k("frame")]),)).iloc[0]
            show_picture(picture(res, f.frame_id))
            st.write(f.description or "The model gave no valid answer for this frame.")
            obj = res.df("""SELECT entity_id AS "ID", type AS "Object", color AS "Colour", details AS "Details", replace(activity,'_',' ') AS "Activity",
                            CAST(stayed_sec AS INTEGER) AS "Seconds in place" FROM objects WHERE frame_id=? ORDER BY id""", (int(f.frame_id),))
            with st.expander(f"Objects in this frame ({len(obj)})"):
                if obj.empty: st.write("The model listed no objects here.")
                else: st.dataframe(obj, hide_index=True)
            st.caption(f"Frame {f.frame_id} · {f.ts} · {f.zone} · altitude {f.altitude:.0f} m · battery {f.battery:.0f}%")
    with right:
        st.markdown("##### Alerts")
        alerts = res.df("SELECT * FROM alerts ORDER BY CASE severity WHEN 'high' THEN 0 WHEN 'medium' THEN 1 ELSE 2 END, ts, id")
        if alerts.empty:
            st.write("Nothing needed attention.")
        with st.container(height=430 if len(alerts) > 3 else "content", border=False):
            for a in alerts.itertuples():
                alert_card(a)
                st.button(f"See frame {a.frame_id}", key=k(f"alert_{a.id}"), on_click=go_to, args=(tab, int(a.frame_id)), type="tertiary")
        st.markdown("##### Log")
        ev = res.df("SELECT substr(ts,12,8) AS time, message AS event FROM events ORDER BY ts, id")
        st.dataframe(ev, hide_index=True, height=min(320, 38 + 35 * max(1, len(ev))))

def ask_section(res, tab):
    """Show the question box and answers for one video.

    The language model answers first. If it is not available, the database answers instead.

    Args:
        res: The opened run (Results).
        tab: 'demo' or 'mine'.
    """
    st.subheader("Ask about this video")
    chat, q = st.session_state.setdefault(f"{tab}_chat", []), None
    row = st.container(horizontal=True)
    for i, example in enumerate(["What objects were in the video?", "Show all car events", "Did anything need attention?"]):
        if row.button(example, key=f"{tab}_ex{i}"): q = example
    q = st.chat_input("Type your question", max_chars=300, key=f"{tab}_q") or q
    if q:
        note = ""
        try:
            if used("question") >= QUESTIONS_A_DAY:
                raise RuntimeError("daily question limit reached")
            with st.spinner("Searching the log"):
                count("question"); text, _, rows = answer_with_ai(res, q)
        except Exception:                               # no key, limit reached or service down: answer without AI
            text, _, rows = answer(res, q)
            note = "The AI model wasn't available, so this answer comes straight from the database."
        chat.insert(0, (q, text, note, rows))
    def show(item):
        """Show one question with its answer and the log rows behind it."""
        q, text, note, rows = item
        st.chat_message("user").write(q)
        with st.chat_message("assistant"):
            st.markdown(text)
            if note: st.caption(note)
            with st.expander("See the log rows used"): st.dataframe(rows, hide_index=True)
    if chat:
        show(chat[0])                                   # the newest answer stays in view
    if len(chat) > 1:
        with st.expander(f"Earlier questions ({len(chat) - 1})"):
            for item in chat[1:10]: show(item)

def forget_upload():
    """Close the uploaded video's results, so another video can be uploaded."""
    st.session_state.pop("mine", None); st.session_state.pop("notice", None)

def upload_page():
    """Let a visitor upload a video, analyse it frame by frame, then show its dashboard.

    It checks the size, length and daily limits first, to protect the free API quota.
    """
    mine = st.session_state.get("mine")
    if mine and Path(mine, "agent.db").exists():        # finished: show this video's dashboard and questions
        if st.session_state.get("notice"): st.warning(st.session_state["notice"])
        res, name = Results(mine), st.session_state["mine_name"]
        st.download_button("Download results", zip_run(mine, name), f"{name}.zip", "application/zip", on_click="ignore", icon=":material/download:",
                           help="To keep these results, unzip the file into the app's results folder. They then appear under Tested video.")
        results_page(res, "mine")
        st.button("Upload another video", on_click=forget_upload)
        return
    st.write("Upload a short drone clip. You'll get its alerts, log and searchable frames, and you can ask questions about it.")
    names = {job: vision.MODELS[key]["model"].split("/")[-1] for job, key in vision.USE.items()}     # follows USE in vision.py
    st.caption(f"Up to {MAX_SECONDS // 60} minutes and 50 MB. The agent looks at up to {MAX_FRAMES} frames. Frames are sent to an outside AI service, so don't upload private footage. "
               f"Models: vision – {names['vision']}, summary – {names['summary']}, questions – {names['questions']}.")
    st.info("For best results, upload a clip of about 30 seconds.", icon=":material/lightbulb:")
    with st.container(border=True):                     # not a form, so that choosing "Other" shows its box at once
        clip = st.file_uploader("Drone video", type=["mp4", "mov", "avi", "mkv", "m4v"])
        zone = st.selectbox("Where is the drone?", [*core.ZONES, OTHER], format_func=lambda z: z + (" (restricted)" if core.ZONES.get(z, {}).get("restricted") else ""))
        if zone == OTHER:
            typed = st.text_input("Type the place", placeholder="rooftop, warehouse, school playground", max_chars=40)
            zone = " ".join(re.sub(r"[^\w\s'-]", " ", typed).split()).lower()    # plain words only, as it goes into the AI prompt
        with st.expander("More options"):
            at = st.time_input("Simulated start time", datetime.strptime("09:00", "%H:%M").time(), step=60)
            battery = st.slider("Simulated battery (%)", 10, 100, 90)
        go = st.button("Analyse video", type="primary")
    if not go:
        return
    if clip is None:
        st.warning("Choose a video first."); return
    if not zone:
        st.warning("Type the place where the drone is, or choose one from the list."); return
    if used("upload") >= UPLOADS_A_DAY or st.session_state.get("uploads", 0) >= UPLOADS_EACH:
        st.warning("The upload limit for today has been reached. It keeps this free demo running for everyone. The demo results still work."); return
    folder = Path(tempfile.mkdtemp(prefix="run_"))
    video = folder / ("clip" + Path(clip.name).suffix.lower()); video.write_bytes(clip.getbuffer())
    cap = vision.cv2.VideoCapture(str(video)); length = cap.get(vision.cv2.CAP_PROP_FRAME_COUNT) / (cap.get(vision.cv2.CAP_PROP_FPS) or 30); cap.release()
    if length > MAX_SECONDS:
        st.warning(f"This video is {length:.0f} seconds long. Please trim it to {MAX_SECONDS} seconds or less."); shutil.rmtree(folder); return
    frames = vision.load_video(video, folder / "frames", max_frames=MAX_FRAMES); video.unlink()
    if not frames:
        st.error("This video couldn't be read. Try saving it as an MP4 (H.264)."); shutil.rmtree(folder); return
    count("upload"); st.session_state["uploads"] = st.session_state.get("uploads", 0) + 1
    agent, done, clock, stopped = core.Agent(folder / "agent.db"), 0, time.time(), ""
    start = datetime.fromisoformat(f"{datetime.now():%Y-%m-%d} {at:%H:%M}")
    bar = st.progress(0.0, "Looking at frame 1")
    left, right = st.columns([3, 2], gap="large"); shot, words = left.empty(), left.empty()
    right.subheader("Alerts as they happen"); quiet = right.empty(); quiet.caption("None yet.")
    for i, (sec, img) in enumerate(frames):
        bar.progress(i / len(frames), f"Looking at frame {i + 1} of {len(frames)}")
        t = core.simulate_telemetry("P1", zone if zone in core.ZONES else next(iter(core.ZONES)), start, sec, battery)
        if zone not in core.ZONES:                      # a typed place has a name but no map position
            t.update(zone=zone, lat=None, lon=None)
        try:
            raw = vision.analyse(img, t, agent)
        except Exception as err:
            stopped = str(err) if isinstance(err, RuntimeError) else "The vision model stopped responding."
            break
        _, analysis, alerts = agent.process(t, raw, f"frames/{img.name}"); done += 1
        shot.image(str(img)); words.write(f"**{t['ts']:%H:%M:%S}** {analysis['description'] or 'No valid answer for this frame.'}")
        for al in alerts:
            quiet.empty()
            with right: alert_card(pd.Series(al))
    bar.empty()
    if not done:
        agent.index.db.close(); shutil.rmtree(folder, ignore_errors=True)
        st.error(f"The video couldn't be analysed. {stopped}"); return
    (folder / "run_info.json").write_text(json.dumps({"models": {"vision": vision.MODELS[vision.USE["vision"]]["model"]}, "frames": done, "seconds": round(time.time() - clock, 1),
        "patrols": [{"id": "P1", "clip": clip.name, "start": f"{start:%Y-%m-%d %H:%M}", "zone": zone, "battery": battery}]}, indent=1), encoding="utf-8")
    try:
        text = summarise(agent.index)
    except Exception:
        text = ""
    (folder / "summary.json").write_text(json.dumps({"overall": text}), encoding="utf-8"); agent.index.db.close()
    st.session_state["mine"], st.session_state["mine_name"] = str(folder), f"run_{datetime.now():%Y-%m-%d_%H-%M-%S}"
    st.session_state["notice"] = f"Stopped after {done} of {len(frames)} frames. {stopped}" if stopped else ""
    st.rerun()

# ---------------- layout ----------------
st.title("Drone Security Analyst")
st.caption("Watches drone video, remembers what it saw, and raises alerts a guard can act on.")
demo_tab, upload_tab = st.tabs(["Tested video", "Upload your video"])
with demo_tab:
    runs = saved_runs()
    if runs:
        pick = next(iter(runs))
        if len(runs) > 1:
            pick = st.selectbox("Choose a tested video", list(runs), key="demo_pick")
        results_page(Results(runs[pick]), "demo")
    else:
        st.info(f"There are no saved results yet. Put a run folder, including agent.db, inside: {HERE / 'results'}")
with upload_tab:
    upload_page()
