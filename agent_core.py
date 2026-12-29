"""The agent's brain: clean-up, memory, alert rules and index.
Same code as Part 2 of the Colab notebook. No AI model needed."""
import json, math, re, sqlite3
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

# ---- The property being guarded (fictional) ----
ZONES = {                      # restricted = vehicles should not be here
    "main gate":    {"lat": 18.53000, "lon": 73.85000, "restricted": False},
    "garage":       {"lat": 18.53060, "lon": 73.85040, "restricted": False},
    "parking lot":  {"lat": 18.53040, "lon": 73.85090, "restricted": False},
    "back fence":   {"lat": 18.53110, "lon": 73.85070, "restricted": True},
}
OPEN_HOUR, CLOSE_HOUR = 6, 22  # outside these hours, any person is worth an alert

# ---- Alert thresholds ----
LOITER_SECONDS   = 15          # same person, same spot, for this long. Short because the demo clips last
                               # 16-24 seconds. A real site would use 60-300.
VISIT_GAP_SEC    = 120         # vehicle unseen for longer than this = a new visit
REPEAT_VISITS    = 2           # visits in a day before we mention it
LOW_BATTERY_PCT  = 25
ALERT_COOLDOWN   = 300         # do not repeat the same alert within this many seconds

# ---- Matching (positions are on a 0-1000 grid, whatever the image size) ----
MAX_MOVE   = 300               # furthest an object can move between frames and still match
SAME_SPOT  = 200               # person moving less than this counts as staying put

OBJECT_TYPES = ["person", "car", "truck", "van", "bus", "motorcycle", "bicycle", "animal", "bag", "other"]
VEHICLES = {"car", "truck", "van", "bus", "motorcycle"}
ACTIVITIES = ["standing", "walking", "running", "sitting", "lying_down", "falling", "fighting",
              "climbing", "carrying_weapon", "looking_into_vehicle", "entering_vehicle", "carrying_item",
              "riding", "driving", "parked", "other"]
TYPE_SYNONYMS = {"pickup": "truck", "pickup truck": "truck", "lorry": "truck", "suv": "car", "sedan": "car",
                 "taxi": "car", "minivan": "van", "man": "person", "woman": "person", "pedestrian": "person",
                 "people": "person", "child": "person", "motorbike": "motorcycle", "scooter": "motorcycle",
                 "bike": "bicycle", "dog": "animal", "cat": "animal", "backpack": "bag", "suitcase": "bag"}

def parse_json(text):
    """Find the JSON object in the model's reply. Returns None if there is no valid one."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        data = json.loads(text[start:end + 1])
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None

def clean_box(box):
    """A box is [left, top, right, bottom] on a 0-1000 grid. Anything else becomes None."""
    try:
        x1, y1, x2, y2 = [min(1000.0, max(0.0, float(v))) for v in box]
        return [x1, y1, x2, y2] if x2 > x1 and y2 > y1 else None
    except (TypeError, ValueError):
        return None

def clean_analysis(data):
    """Turn raw model output into a predictable record."""
    if not isinstance(data, dict):
        return {"description": "", "objects": [], "ok": False}
    objects = []
    for o in data.get("objects") or []:
        if not isinstance(o, dict):
            continue
        kind = str(o.get("type", "other")).strip().lower()
        kind = TYPE_SYNONYMS.get(kind, kind)
        act = str(o.get("activity", "other")).strip().lower().replace(" ", "_")
        color = str(o.get("color") or "").strip().lower()
        objects.append({
            "type": kind if kind in OBJECT_TYPES else "other",
            "color": "" if color in {"unknown", "none", "n/a", "unclear"} else color,
            "details": str(o.get("details") or "").strip(),
            "activity": act if act in ACTIVITIES else "other",
            "box": clean_box(o.get("bbox")),
        })
    return {"description": str(data.get("description") or "").strip(), "objects": objects, "ok": True}

def label(o):
    """Readable name, such as 'Blue Ford F150' or 'Person in red jacket'."""
    text = o["details"] or o["type"]
    if o["color"] and o["type"] != "person" and o["color"] not in text.lower():
        text = f"{o['color']} {text}"
    if o["type"] == "person" and "person" not in text.lower():
        text = f"person, {text}"
    return text[:1].upper() + text[1:]

def centre(box):
    """Return the middle point (x, y) of a box, or None if there is no box."""
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2) if box else None

def distance(a, b):
    """Return the straight-line distance between two points, or None if either is missing."""
    return math.dist(a, b) if a and b else None

GENERIC = {"a", "the", "in", "with", "and", "of", "vehicle", "car", "truck", "van", "bus", "pickup",
           "motorcycle", "dark", "light", "small", "large", "parked", "driving"}

def detail_words(o):
    """Return the words that make an object special, such as 'f150', without common words."""
    words = set(re.findall(r"[a-z0-9]+", o["details"].lower().replace("-", "")))
    return words - GENERIC - {o["color"]}

class Memory:
    """Remembers every object seen, so that separate frames become one story."""
    def __init__(self):
        """Start with no known objects."""
        self.entities, self.counts = {}, defaultdict(int)

    def _score(self, o, e, ts, patrol_id):
        """Lower is better. None means 'cannot be the same object'."""
        if o["type"] != e["type"]:
            return None
        clash = bool(o["color"] and e["color"] and o["color"] != e["color"])
        if clash and o["type"] != "person":
            return None
        gap = (ts - e["last_seen"]).total_seconds()
        if patrol_id == e["patrol_id"] and gap <= VISIT_GAP_SEC:
            d = distance(centre(o["box"]), e["centre"])
            if d is None:
                return 500                      # no position available: allowed, but a weak match
            if d > MAX_MOVE:
                return None
            return d + (150 if clash else 0)    # clothes can look "black", then "blue": a doubt, not a no
        if o["type"] in VEHICLES and o["color"] and o["color"] == e["color"] and detail_words(o) & detail_words(e):
            return 600                          # a known vehicle coming back
        return None

    def update(self, objects, ts, zone, patrol_id):
        """Attach an entity to every object. Best matches are taken first, one entity per object."""
        pairs = []
        for i, o in enumerate(objects):
            for eid, e in self.entities.items():
                s = self._score(o, e, ts, patrol_id)
                if s is not None:
                    pairs.append((s, i, eid))
        used_objects, used_entities, match = set(), set(), {}
        for s, i, eid in sorted(pairs):
            if i not in used_objects and eid not in used_entities:
                match[i] = eid
                used_objects.add(i); used_entities.add(eid)

        results = []
        for i, o in enumerate(objects):
            c, is_new, new_visit = centre(o["box"]), i not in match, False
            if is_new:
                self.counts[o["type"]] += 1
                eid = f"{o['type']}-{self.counts[o['type']]}"
                e = self.entities[eid] = {"entity_id": eid, "type": o["type"], "color": o["color"],
                                          "details": o["details"], "label": label(o), "first_seen": ts,
                                          "visits": [ts], "spot": c, "spot_since": ts}
            else:
                e = self.entities[match[i]]
                if (ts - e["last_seen"]).total_seconds() > VISIT_GAP_SEC or patrol_id != e["patrol_id"]:
                    new_visit = True
                    e["visits"].append(ts)
                    e["spot"], e["spot_since"] = c, ts
                moved = distance(c, e["spot"])
                if zone != e["zone"] or (moved is not None and moved > SAME_SPOT):
                    e["spot"], e["spot_since"] = c, ts      # it moved away, so restart the clock
                e["color"] = e["color"] or o["color"]
            e.update(last_seen=ts, zone=zone, centre=c, patrol_id=patrol_id, activity=o["activity"])
            results.append({**o, "entity": e, "is_new": is_new, "new_visit": new_visit,
                            "stayed_sec": (ts - e["spot_since"]).total_seconds()})
        return results

    def context(self, ts, patrol_id, limit=8):
        """Short text about what is currently in view. It goes into the next prompt."""
        recent = [e for e in self.entities.values()
                  if e["patrol_id"] == patrol_id and (ts - e["last_seen"]).total_seconds() <= VISIT_GAP_SEC]
        recent.sort(key=lambda e: e["last_seen"], reverse=True)
        return "; ".join(f"{e['label']} ({e['activity']})" for e in recent[:limit]) or "nothing yet"

DANGER = {   # activity: (severity, title, recommended action)
    "fighting":        ("high", "Fight in progress",    "Send security now and keep the drone on the scene."),
    "carrying_weapon": ("high", "Possible weapon seen", "Do not approach. Verify the frame, then call the police."),
    "falling":         ("high", "Person falling",       "Check on them now and send first aid if needed."),
    "lying_down":      ("high", "Person on the ground", "Check whether they are hurt. Call an ambulance if they do not respond."),
    "climbing":        ("high", "Person climbing",      "Check for a break-in at the perimeter and send a guard."),
    "looking_into_vehicle": ("medium", "Person looking into a vehicle", "Keep the drone on them and check whether it is their vehicle."),
}

def after_hours(ts):
    """Return True if the time is outside the property's opening hours."""
    return not (OPEN_HOUR <= ts.hour < CLOSE_HOUR)

def person_name(o):
    """Return a readable name for a person, for use in alert messages."""
    return "Person" if o["label"].lower() == "person" else o["label"]

class Rules:
    """Checks each frame against the alert rules. No AI is used, so every alert can be explained."""
    def __init__(self):
        """Start with no alerts raised yet."""
        self.last_fired = {}

    def check(self, seen, telemetry):
        """Check one frame against all the rules.

        Args:
            seen: Objects returned by Memory.update().
            telemetry: The drone's state for this frame.

        Returns:
            A list of new alerts, each with a severity, message and recommendation.
        """
        ts, zone, found = telemetry["ts"], telemetry["zone"], []
        when = ts.strftime("%H:%M")

        def add(rule, severity, key, message, action, entity_id=None):
            """Record an alert, unless the same one was raised within the cooldown time."""
            last = self.last_fired.get((rule, key))
            if last and (ts - last).total_seconds() < ALERT_COOLDOWN:
                return
            self.last_fired[(rule, key)] = ts
            found.append({"rule": rule, "severity": severity, "message": f"{message}, {when}.",
                          "recommendation": action, "entity_id": entity_id})

        for o in seen:
            e = o["entity"]; eid = e["entity_id"]
            if o["type"] == "person":
                who = person_name(e)
                if o["activity"] in DANGER:
                    severity, title, action = DANGER[o["activity"]]
                    add("danger", severity, (o["activity"], zone), f"{title} at {zone}", action, eid)
                if o["stayed_sec"] >= LOITER_SECONDS:
                    night = after_hours(ts)
                    add("loitering", "high" if night else "medium", eid,
                        f"{who} loitering at {zone}",
                        "Send a guard and use the drone speaker." if night else "Keep watching. Send a guard if they stay.", eid)
                elif after_hours(ts):
                    add("after_hours", "medium", eid, f"{who} at {zone} after hours",
                        "Check whether this person is expected.", eid)
            if o["type"] in VEHICLES:
                if ZONES.get(zone, {}).get("restricted"):
                    add("restricted_zone", "high", eid, f"{e['label']} in restricted area {zone}",
                        "Identify the driver and move the vehicle.", eid)
                today = [v for v in e["visits"] if v.date() == ts.date()]
                if o["new_visit"] and len(today) >= REPEAT_VISITS:
                    add("repeat_visit", "low", (eid, len(today)), f"{e['label']} seen {len(today)} times today, now at {zone}",
                        "Check it against the expected visitors list.", eid)
        if telemetry["battery"] < LOW_BATTERY_PCT:
            add("low_battery", "medium", telemetry["patrol_id"], f"Drone battery at {telemetry['battery']:.0f}% near {zone}",
                "Return the drone to its dock.")
        return found

SCHEMA = """
CREATE TABLE frames(frame_id INTEGER PRIMARY KEY, patrol_id TEXT, ts TEXT, zone TEXT, lat REAL, lon REAL,
    altitude REAL, battery REAL, image TEXT, description TEXT, ok INTEGER);
CREATE TABLE objects(id INTEGER PRIMARY KEY, frame_id INTEGER, entity_id TEXT, type TEXT, color TEXT,
    details TEXT, activity TEXT, box TEXT, stayed_sec REAL);
CREATE TABLE events(id INTEGER PRIMARY KEY, frame_id INTEGER, ts TEXT, entity_id TEXT, message TEXT);
CREATE TABLE alerts(id INTEGER PRIMARY KEY, frame_id INTEGER, ts TEXT, rule TEXT, severity TEXT,
    entity_id TEXT, message TEXT, recommendation TEXT);
CREATE INDEX idx_frames_ts ON frames(ts);
CREATE INDEX idx_objects_type ON objects(type, color);
CREATE VIRTUAL TABLE frames_fts USING fts5(text);
"""

class Index:
    """The searchable SQLite database of frames, objects, events and alerts."""
    def __init__(self, path=":memory:"):
        """Create an empty database.

        Args:
            path: File to create, or ':memory:' for a temporary database. An old file is replaced.
        """
        if path != ":memory:":
            Path(path).unlink(missing_ok=True)      # start clean on every run
        self.db = sqlite3.connect(path)
        self.db.executescript(SCHEMA)

    def df(self, sql, params=()):
        """Run a SQL query and return the result as a pandas table."""
        return pd.read_sql_query(sql, self.db, params=params)

    def add_frame(self, t, image, analysis, seen, alerts):
        """Save one frame with its telemetry, objects, events and alerts.

        Args:
            t: Telemetry for the frame.
            image: Path of the picture.
            analysis: Cleaned model output.
            seen: Objects returned by Memory.update().
            alerts: Alerts returned by Rules.check().

        Returns:
            The new frame's number.
        """
        ts, cur = t["ts"].isoformat(sep=" ", timespec="seconds"), self.db.cursor()
        cur.execute("INSERT INTO frames(patrol_id,ts,zone,lat,lon,altitude,battery,image,description,ok) VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (t["patrol_id"], ts, t["zone"], t["lat"], t["lon"], t["altitude"], t["battery"], str(image or ""),
                     analysis["description"], int(analysis["ok"])))
        fid = cur.lastrowid
        words = [analysis["description"], t["zone"]]
        for o in seen:
            e = o["entity"]
            cur.execute("INSERT INTO objects(frame_id,entity_id,type,color,details,activity,box,stayed_sec) VALUES(?,?,?,?,?,?,?,?)",
                        (fid, e["entity_id"], o["type"], o["color"], o["details"], o["activity"], json.dumps(o["box"]), o["stayed_sec"]))
            words += [o["type"], o["color"], o["details"], o["activity"]]
            if o["is_new"] or o["new_visit"]:
                again = f" again (visit {len(e['visits'])})" if o["new_visit"] else ""
                cur.execute("INSERT INTO events(frame_id,ts,entity_id,message) VALUES(?,?,?,?)",
                            (fid, ts, e["entity_id"], f"{label(o)} spotted{again} at {t['zone']}, {t['ts']:%H:%M}."))
        for a in alerts:
            cur.execute("INSERT INTO alerts(frame_id,ts,rule,severity,entity_id,message,recommendation) VALUES(?,?,?,?,?,?,?)",
                        (fid, ts, a["rule"], a["severity"], a["entity_id"], a["message"], a["recommendation"]))
        cur.execute("INSERT INTO frames_fts(rowid,text) VALUES(?,?)", (fid, " ".join(words)))
        self.db.commit()
        return fid

    def search(self, type=None, color=None, activity=None, zone=None, start=None, end=None, text=None, limit=200):
        """Search by object, time, place or words. Times are 'HH:MM' or 'YYYY-MM-DD HH:MM'."""
        sql = """SELECT f.frame_id, f.ts, f.zone, o.entity_id, o.type, o.color, o.details, o.activity, f.description
                 FROM frames f LEFT JOIN objects o ON o.frame_id = f.frame_id WHERE 1=1"""
        p = []
        for col, val in (("o.type", type), ("o.activity", activity), ("f.zone", zone)):
            if val:
                sql += f" AND {col} = ?"; p.append(val.lower())
        if color:
            sql += " AND o.color LIKE ?"; p.append(f"%{color.lower()}%")
        for op, val in ((">=", start), ("<=", end)):
            if val:
                col = "substr(f.ts,12,5)" if len(val) <= 5 else "substr(f.ts,1,16)"
                sql += f" AND {col} {op} ?"; p.append(val)
        if text:
            words = re.findall(r"\w+", text)
            if words:
                sql += " AND f.frame_id IN (SELECT rowid FROM frames_fts WHERE frames_fts MATCH ?)"
                p.append(" ".join(f'"{w}"' for w in words))
        return self.df(sql + " ORDER BY f.ts, f.frame_id LIMIT ?", p + [limit])

class Agent:
    """Joins memory, rules and index. Every frame goes through process()."""
    def __init__(self, db_path=":memory:"):
        """Create the memory, the rules and an empty database."""
        self.memory, self.rules, self.index = Memory(), Rules(), Index(db_path)
        self.recent = []                                # last few descriptions, for context

    def process(self, telemetry, raw, image=None):
        """Handle one frame: clean, remember, check the rules, then store.

        Args:
            telemetry: The drone's state for this frame.
            raw: The model's answer, or a typed description in tests.
            image: Path of the picture, if there is one.

        Returns:
            (frame number, cleaned analysis, new alerts)
        """
        analysis = clean_analysis(raw)
        seen = self.memory.update(analysis["objects"], telemetry["ts"], telemetry["zone"], telemetry["patrol_id"])
        alerts = self.rules.check(seen, telemetry)
        fid = self.index.add_frame(telemetry, image, analysis, seen, alerts)
        if analysis["description"]:
            self.recent = (self.recent + [f"{telemetry['ts']:%H:%M:%S} {analysis['description']}"])[-2:]
        return fid, analysis, alerts

def simulate_telemetry(patrol_id, zone, start, seconds, battery_start=95.0):
    """Drone state for one frame. The drone hovers near the zone, so its position drifts slightly."""
    z, ts = ZONES[zone], start + timedelta(seconds=seconds)
    return {"patrol_id": patrol_id, "ts": ts, "zone": zone,
            "lat": round(z["lat"] + 0.00002 * math.sin(seconds / 9), 6),
            "lon": round(z["lon"] + 0.00002 * math.cos(seconds / 7), 6),
            "altitude": round(30 + 1.5 * math.sin(seconds / 11), 1),
            "battery": round(max(0.0, battery_start - seconds / 20), 1)}
