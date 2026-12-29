"""The eyes: cuts a video into frames and asks a vision model to describe each one.
Same code as Parts 4 and 5 of the notebook. Keys come from Streamlit's Secrets, never from this file."""
import base64, io, re, time
from pathlib import Path

import cv2
import streamlit as st
from openai import OpenAI
from PIL import Image

from agent_core import ACTIVITIES, OBJECT_TYPES, parse_json

# ---- Which AI model does which job? ----
# Pick a name from MODELS for each job. They can be the same or different.
USE = {
    "vision":    "gemini_4",        # looks at each frame
    "summary":   "groq",    # writes the summary
    "questions": "groq",    # answers questions
}
# To add a model, copy a line and change the values. "box_order" is how that model writes box positions.
GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ   = "https://api.groq.com/openai/v1"
MODELS = {
    "gemini":      {"model": "gemini-3.5-flash-lite", "secret": "GEMINI_API_KEY", "effort": "low",  "url": GEMINI, "box_order": "top_first"},
    "gemini_best": {"model": "gemini-3.8-flash",      "secret": "GEMINI_API_KEY", "effort": "low",  "url": GEMINI, "box_order": "top_first"},
    "gemini_4":    {"model": "gemini-4-hydrogen",     "secret": "GEMINI_API_KEY", "effort": "low",  "url": GEMINI, "box_order": "top_first"},
    "groq":        {"model": "qwen/qwen3.8-27b",      "secret": "GROQ_API_KEY",   "effort": "none", "url": GROQ,   "box_order": "left_first"},
    "groq_small":  {"model": "openai/gpt-oss-20b",    "secret": "GROQ_API_KEY",   "effort": "low",  "url": GROQ,   "box_order": "left_first"},   # text only
}
assert all(name in MODELS for name in USE.values()), "USE has a name that is not in MODELS"
assert USE["vision"] != "groq_small", "groq_small reads text only. Choose gemini, gemini_best or groq for vision."

MAX_SIDE = 1280                                         # shrink big images to save tokens
_clients, _no_effort = {}, set()

def get_client(name):
    """Return a connection to one model's service, using the key stored in Secrets.

    Args:
        name: A name from MODELS.
    """
    if name not in _clients:
        m = MODELS[name]
        try:
            key = st.secrets[m["secret"]]
        except (KeyError, FileNotFoundError):
            raise RuntimeError(f"The app owner has not added {m['secret']} yet.") from None
        _clients[name] = OpenAI(api_key=key.strip(), base_url=m["url"], max_retries=0, timeout=90)
    return _clients[name]

def open_image(path):
    """Open a picture and shrink it to MAX_SIDE, which saves tokens."""
    img = Image.open(path).convert("RGB"); img.thumbnail((MAX_SIDE, MAX_SIDE)); return img

def wait_time(err):
    """Seconds the service asks us to wait."""
    headers = getattr(getattr(err, "response", None), "headers", None) or {}
    try:
        return float(headers.get("retry-after"))
    except (TypeError, ValueError):
        m = re.search(r"retry(?:Delay| in)\D{0,8}([\d.]+)", str(err), re.I)
        return float(m[1].rstrip(".")) if m else 20.0

def chat(prompt, image=None, max_tokens=900, job="vision", model=None):
    """job picks the model from USE. model overrides it, which is handy for comparisons."""
    name = model or USE[job]; m = MODELS[name]; client = get_client(name)
    content = [{"type": "text", "text": prompt}]
    if image:
        buf = io.BytesIO(); open_image(image).save(buf, "JPEG", quality=88)
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()}})
    for attempt in range(4):
        effort = None if name in _no_effort else m["effort"]
        room = 0 if effort == "none" or m["effort"] is None else 2500    # models that think first need extra space
        try:
            r = client.chat.completions.create(model=m["model"], messages=[{"role": "user", "content": content}], temperature=0,
                                               max_tokens=max_tokens + room, extra_body={"reasoning_effort": effort} if effort else {})
            return (r.choices[0].message.content or "").split("</think>")[-1].strip()
        except Exception as err:
            code, text = getattr(err, "status_code", None), str(err)
            if code == 400 and effort and re.search("reasoning|thinking", text, re.I):
                _no_effort.add(name); continue          # this model does not accept the setting
            if code in (401, 403) or (code == 400 and "api key" in text.lower()):
                raise RuntimeError(f"{name}: key refused. Check {m['secret']}. {text[:200]}") from None
            if code == 404:
                raise RuntimeError(f"{name}: model '{m['model']}' not found. Check its name in MODELS.") from None
            if code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            wait = wait_time(err) if code == 429 else 5 * (attempt + 1)
            if code == 429 and (wait > 60 or re.search(r"per ?day", text, re.I)):
                raise RuntimeError(f"{name}: daily free limit reached. Choose another model in USE, or try again later.") from None
            print(f"   {name}: waiting {wait:.0f}s (limit reached or service busy)")
            time.sleep(wait + 1)

PROMPT = """You are the vision system of a security drone. Describe what is visible in this aerial image.

Drone: {time}, over the {zone}, altitude {altitude} m.
Earlier frames: {recent}
Seen a moment ago: {known}

Rules:
- Only report what is visible in THIS image. The earlier notes are background and may be out of date.
- List each person and each moving or notable vehicle separately, most important first, at most 12 objects.
- If you are unsure about something, leave it out or use "other". Do not guess a car's make.
- "bbox" is {box_words} on a 0-1000 grid.

type must be one of: {types}
activity must be one of: {activities}

Reply with JSON only:
{{"description": "one or two factual sentences about the scene and what people are doing",
 "objects": [{{"type": "person", "color": "", "details": "person in red jacket", "activity": "walking", "bbox": [0, 0, 0, 0]}}]}}"""

BOX_WORDS = {"left_first": "[left, top, right, bottom]", "top_first": "[top, left, bottom, right]"}

def read_reply(text, name):
    """Parse the reply and put every box in the same order: [left, top, right, bottom]."""
    data = parse_json(text)
    if data and MODELS[name]["box_order"] == "top_first":
        for o in data.get("objects") or []:
            if isinstance(o, dict) and isinstance(o.get("bbox"), list) and len(o["bbox"]) == 4:
                top, left, bottom, right = o["bbox"]
                o["bbox"] = [left, top, right, bottom]
    return data

def analyse(image, t, agent, model=None):
    """Ask the model about one frame. Replies are saved, so a re-run with the same prompt is instant."""
    name = model or USE["vision"]
    prompt = PROMPT.format(box_words=BOX_WORDS[MODELS[name]["box_order"]], time=t["ts"].strftime("%H:%M:%S"), zone=t["zone"], altitude=t["altitude"],
                           recent=" | ".join(agent.recent) or "none", known=agent.memory.context(t["ts"], t["patrol_id"]),
                           types=", ".join(OBJECT_TYPES), activities=", ".join(ACTIVITIES))
    reply = chat(prompt, image, model=name)
    data = read_reply(reply, name)
    if data is None:                                    # one retry, asking for a shorter answer
        reply = chat(prompt + "\nKeep it short: at most 6 objects. Valid JSON only.", image, model=name)
        data = read_reply(reply, name)
    return data

def load_video(path, out_dir, every_sec=1.5, change=4.0, max_gap=6.0, max_frames=15):
    """Cut a video into frames. Returns [(seconds, image_path)]."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    if seconds > every_sec * max_frames:                # long video: look less often, but cover all of it
        every_sec = seconds / max_frames
    step = max(1, round(fps * every_sec))
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    out, last, last_sec, looked, i = [], None, None, 0, 0
    while len(out) < max_frames:
        if not cap.grab():
            break
        if i % step == 0:
            ok, img = cap.retrieve()
            if not ok:
                break
            looked += 1
            sec, small = i / fps, cv2.cvtColor(cv2.resize(img, (160, 90)), cv2.COLOR_BGR2GRAY)
            if last is None or cv2.absdiff(small, last).mean() >= change or sec - last_sec >= max_gap:
                h, w = img.shape[:2]
                if max(h, w) > 1280:                    # smaller files keep the deployed app light
                    img = cv2.resize(img, (round(w * 1280 / max(h, w)), round(h * 1280 / max(h, w))))
                dst = out_dir / f"{i:06d}.jpg"; cv2.imwrite(str(dst), img)
                out.append((sec, dst)); last, last_sec = small, sec
        i += 1
    cap.release()
    return out
