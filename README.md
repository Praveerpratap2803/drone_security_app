# Drone Security Analyst

An AI agent that watches drone video of a property, remembers what it saw, and raises alerts a guard can act on.

A drone can record hours of video a day, and nobody has time to watch it all. This agent describes each frame, follows people and vehicles over time, warns when something needs attention, and lets you search the video or ask questions about it.

**Author:** Praveer Pratap

> The video is real, but the drone telemetry (time, position, altitude and battery) is simulated.

## What it does

- **Describes frames.** A vision model lists the people, vehicles and activities in each frame.
- **Remembers.** Each object gets an ID, such as `person-1`, and is followed from frame to frame.
- **Raises alerts.** Six rules check every frame, and each alert comes with a recommended action.
- **Indexes the video.** Every frame can be searched by word, time or object.
- **Summarises.** One sentence describes the whole video.
- **Answers questions**, such as "Did anything need attention?", using only what was logged.

## The app

| Tab | What you can do |
|---|---|
| **Tested video** | Explore a saved run. If there are several, choose one from a list. |
| **Upload your video** | Analyse your own clip, then explore it in the same way and download the results. |

Both tabs show the same three sections:

1. **AI summary:** one sentence about the video.
2. **Ask about this video:** example questions, a question box and the answers.
3. **Dashboard:** search, frames with boxes, objects in each frame, alerts and the log.

## How it works

**The main idea: the AI model sees, and Python decides.** The model only reports what is visible in one frame. One picture can show a person standing, but not that they have stood there for 15 seconds. Python connects the frames and applies the rules, so the same input always gives the same alert, and every alert can be explained.

```mermaid
flowchart TD
    V[Drone video] --> P[Pick frames]
    P --> M[Vision model describes one frame]
    T[Simulated telemetry] --> M
    M --> C[Clean up the reply]
    C --> R[Memory: match objects over time]
    R -->|context for the next frame| M
    R --> A[Alert rules]
    T --> A
    A --> D[(SQLite index)]
    D --> B[Dashboard and search]
    D --> S[AI summary]
    D --> Q[Questions and answers]
```

1. **Pick frames.** The app looks every 1.5 seconds, or less often for longer clips so that 15 frames cover the whole video. A frame is kept if the picture changed, or if 6 seconds have passed.
2. **Add telemetry.** Each frame gets a simulated time, place, altitude and battery level.
3. **Describe.** The vision model receives the picture, the telemetry and a short note about recent frames, and replies in JSON.
4. **Clean up.** Different words for the same thing are joined ("pickup" becomes "truck"), and impossible boxes are removed.
5. **Remember.** Objects are matched by type, colour and distance moved.
6. **Check the rules** and add a recommendation to each alert.
7. **Store** everything in SQLite, linked to its frame.

### Memory

- **Within one video**, an object keeps its ID if it has the same type and hasn't moved too far since it was last seen.
- **Between visits**, only vehicles are matched, and only when the colour and another detail agree. "White car" alone is not enough.
- **People are never matched between visits.** A wrong claim about someone's identity is worse than no claim.

### Alert rules

| Rule | When it fires | Level |
|---|---|---|
| Danger | Fighting, a weapon, a fall, a person on the ground, climbing | High |
| Danger | Looking into a vehicle | Medium |
| Loitering | The same person stays in one spot for 15 seconds | Medium by day, high after hours |
| After hours | A person is seen between 22:00 and 06:00 | Medium |
| Restricted zone | A vehicle is seen at the back fence | High |
| Repeat visit | The same vehicle returns on the same day | Low |
| Low battery | The drone's battery is below 25% | Medium |

The same alert is not repeated within 5 minutes. The loitering limit is short because the test clips are short. A real site might use 60 seconds or more.

### Questions

A question takes three steps, so that answers come from the log and not from the model's imagination:

1. A language model turns the question into a search filter, such as `type = truck`.
2. SQLite finds the matching rows. No AI is used here.
3. The model writes an answer from those rows and names the frames.

If the model is not available, the app answers directly from the database and says so. **Search frames** never uses an AI model.

### The database

| Table | Stores |
|---|---|
| `frames` | Time, place, telemetry, picture and description |
| `objects` | Each object, with its ID, activity, position and time in place |
| `events` | First sightings and return visits |
| `alerts` | Rule, level, message and recommendation |
| `frames_fts` | Words, for full-text search |

## Project files

```
drone_security_app/
├── app.py               The pages
├── agent_core.py        Clean-up, memory, alert rules and database
├── vision.py            Picking frames and connecting to the AI models
├── ask.py               Summary, questions and answers
├── requirements.txt     Python libraries
├── .streamlit/
│   ├── config.toml      Colours and upload size
│   └── secrets.toml     Your API keys (create this yourself, never commit it)
└── results/             Saved runs shown in the Tested video tab
```

## Run it on your computer

You need Python 3.10 or newer, and an API key for each model service you use.

**1. Create a separate environment**, so the libraries don't affect other projects.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
source venv/bin/activate       # Mac or Linux
```

**2. Install the libraries.**

```bash
pip install -r requirements.txt
```

**3. Add your API keys** in a new file called `.streamlit/secrets.toml`. It is listed in `.gitignore`, so Git leaves it out.

```toml
GEMINI_API_KEY = "your key"
GROQ_API_KEY = "your key"
```

**4. Start the app.**

```bash
streamlit run app.py
```

It opens at `http://localhost:8501`.

## Choose the AI models

Each job can use a different model. Change the names in `USE`, near the top of `vision.py`:

```python
USE = {
    "vision":    "gemini",       # looks at each frame
    "summary":   "groq_small",   # writes the summary
    "questions": "groq_small",   # answers questions
}
```

| Name | Model | Reads images | Key |
|---|---|---|---|
| `gemini` | `gemini-3.5-flash-lite` | Yes | `GEMINI_API_KEY` |
| `gemini_best` | `gemini-3.8-flash` | Yes | `GEMINI_API_KEY` |
| `gemini_4` | `gemini-4-hydrogen` | Yes | `GEMINI_API_KEY` |
| `groq` | `qwen/qwen3.8-27b` | Yes | `GROQ_API_KEY` |
| `groq_small` | `openai/gpt-oss-20b` | No | `GROQ_API_KEY` |

To add another model with an OpenAI-compatible API, copy a line in `MODELS` and change its values.

## Change the settings

| Setting | File |
|---|---|
| Zones, opening hours, loitering time, low-battery level | Top of `agent_core.py` |
| Activities that count as danger, and their advice | `DANGER` in `agent_core.py` |
| Upload and question limits | `MAX_FRAMES` and the names beside it in `app.py` |
| The instructions given to the vision model | `PROMPT` in `vision.py` |

## Add a tested video

1. Upload and analyse a clip in the **Upload your video** tab.
2. Press **Download results**.
3. Unzip the file into the `results` folder.
4. Refresh the app. The newest run opens first.

Each run needs its `agent.db` file and `frames` folder.

## Deploy it on Streamlit Community Cloud

1. Push this project to GitHub.
2. Sign in at [share.streamlit.io](https://share.streamlit.io) and create an app from the repository, with `app.py` as the main file.
3. Paste your keys into the app's **Secrets** settings, in the same format as `secrets.toml`.

## Limits and privacy

- **Uploads:** up to 2 minutes and 50 MB, with at most 15 frames analysed. Clips of about 30 seconds work best.
- **Daily limits:** 20 uploads and 60 questions across all visitors, to protect the free API quota. Each visitor can upload 3 videos per session.
- **Privacy:** frames are sent to the chosen AI service, so don't upload private footage. The video file is deleted once its frames are extracted. The frames and results stay in a temporary folder on the server until it is cleared.

## Known limitations

- Telemetry is simulated. A real drone would supply its own time and position.
- Very small people can be missed.
- A fast-moving camera can confuse the tracking, because matching uses the position in the picture.
- In crowded car parks, parked cars can receive several IDs, so the object count is approximate.
- Fast events between two frames can be missed.
- It processes recorded clips, not a live stream.

## How it could scale

- Run a small, fast detector on every frame, and call the vision model only when something changes.
- Send frames from many drones through a shared queue.
- Replace SQLite with a server database, and keep pictures in cloud storage.
- Work out the zone from GPS coordinates and a site map.
