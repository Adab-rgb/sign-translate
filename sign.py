"""
Sign language -> text demo using Gemini's video understanding.
Purpose: show what a general-purpose multimodal model can and cannot do,
and log every test so the results can go into the barriers report.

Setup:
    pip install streamlit google-genai opencv-python pandas
    export GEMINI_API_KEY="your-key"      (Windows: set GEMINI_API_KEY=your-key)
    streamlit run app.py
"""

import os
import tempfile
import time
from datetime import datetime

import pandas as pd
import streamlit as st
from google import genai

# Model names change often. Check the current list at ai.google.dev and edit here.
DEFAULT_MODEL = "gemini-3.5-flash-lite"
LOG_FILE = "test_log.csv"

PROMPT = """You are analysing a video of a person using {language}.
Task: transcribe what is being signed into English.

Rules:
- Describe only what you can actually see. Do NOT guess to produce a fluent sentence.
- If the signing is fingerspelled, list the letters you see in order.
- If a sign is unclear, write [unclear] in its place.
- Finish with a line 'CONFIDENCE: low/medium/high' and one line on what made it hard.

- If more than one person is signing, label each person consistently as
  "Observer 1", "Observer 2", etc. Identify them only by what is visible
  (position in frame, clothing). Do not guess anything else about them.
  Attribute every segment to the observer who signed it.
- If the video is longer than about 10 seconds, break the translation into
  segments with approximate timestamps (mm:ss), one segment per sentence or phrase.

Format:
OBSERVERS: <one line per person: label + visible description, e.g. 'Observer 1: left of frame, blue shirt'>
TRANSLATION: <full text>
SEGMENTS: <one per line as 'mm:ss - mm:ss | Observer N | text'; write 'n/a' for short single-signer clips>
SIGNS OBSERVED: <comma separated list of signs/letters>
CONFIDENCE: <level>
NOTES: <one line>
"""

st.set_page_config(page_title="Sign Language -> Text (Gemini)", layout="wide")
st.title("Sign Language to Text: Gemini demo")
st.caption("Research demo. Outputs are unreliable by design; that is what we are measuring.")

def get_api_key() -> str:
    """Key lives in .streamlit/secrets.toml or the GEMINI_API_KEY env var, never in code."""
    try:
        return st.secrets["GEMINI_API_KEY"]
    except Exception:
        return os.getenv("GEMINI_API_KEY", "")


default_key = get_api_key()

with st.sidebar:
    key_input = st.text_input(
        "Gemini API key (optional)",
        type="password",
        help="Leave blank to use the default key configured for this app.",
    )
    api_key = key_input.strip() or default_key
    model = st.text_input("Model", value=DEFAULT_MODEL)
    language = st.selectbox("Sign language", ["American Sign Language (ASL)", "Indian Sign Language (ISL)"])
    test_type = st.selectbox("Test type", ["Fingerspelling", "Isolated word", "Short phrase", "Sentence"])

tab_upload, tab_record, tab_log = st.tabs(["Upload clip", "Record from webcam", "Results log"])


def record_webcam(seconds: int) -> str | None:
    """Record from the default webcam. Works only when Streamlit runs on your own machine."""
    import cv2

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        return None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    path = os.path.join(tempfile.gettempdir(), f"rec_{int(time.time())}.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (width, height))
    preview = st.empty()
    end = time.time() + seconds
    while time.time() < end:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(frame)
        preview.image(frame, channels="BGR", caption=f"Recording... {int(end - time.time())}s left")
    cap.release()
    writer.release()
    preview.empty()
    return path


def ask_gemini(video_path: str) -> str:
    client = genai.Client(api_key=api_key)
    uploaded = client.files.upload(file=video_path)
    while uploaded.state.name == "PROCESSING":  # wait for server-side video processing
        time.sleep(2)
        uploaded = client.files.get(name=uploaded.name)
    if uploaded.state.name != "ACTIVE":
        raise RuntimeError(f"File processing failed: {uploaded.state.name}")
    resp = client.models.generate_content(
        model=model,
        contents=[uploaded, PROMPT.format(language=language)],
    )
    return resp.text


def run_test(video_path: str, expected: str):
    if not api_key:
        st.error("No API key found. Paste one in the sidebar, or set GEMINI_API_KEY in .streamlit/secrets.toml or as an environment variable.")
        return
    st.video(video_path)
    with st.spinner("Sending to Gemini..."):
        start = time.time()
        try:
            output = ask_gemini(video_path)
        except Exception as e:  # show API errors (quota, bad model name, etc.)
            st.error(f"API error: {e}")
            return
        latency = round(time.time() - start, 1)
    st.subheader("Gemini output")
    st.code(output)
    st.caption(f"Latency: {latency}s")

    row = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "language": language,
        "test_type": test_type,
        "expected": expected,
        "model_output": output.replace("\n", " | "),
        "latency_s": latency,
        "correct (fill in)": "",
    }
    df = pd.DataFrame([row])
    df.to_csv(LOG_FILE, mode="a", header=not os.path.exists(LOG_FILE), index=False)
    st.success(f"Logged to {LOG_FILE}. Mark correct/incorrect in the Results log tab or the CSV.")


with tab_upload:
    expected_u = st.text_input("What was actually signed? (ground truth)", key="exp_u")
    clip = st.file_uploader("Video clip (any length; a few minutes is fine)", type=["mp4", "mov", "webm"])
    if clip and st.button("Translate uploaded clip"):
        suffix = os.path.splitext(clip.name)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(clip.read())
        run_test(tmp.name, expected_u)

with tab_record:
    expected_r = st.text_input("What will you sign? (ground truth)", key="exp_r")
    secs = st.slider("Recording length (seconds)", 3, 180, 20)
    st.caption("Needs a local webcam. Sign clearly, hands fully in frame, plain background, good light.")
    if st.button("Start recording"):
        path = record_webcam(secs)
        if path is None:
            st.error("Could not open webcam. Use the upload tab instead.")
        else:
            run_test(path, expected_r)

with tab_log:
    if os.path.exists(LOG_FILE):
        log = pd.read_csv(LOG_FILE)
        edited = st.data_editor(log, num_rows="dynamic", use_container_width=True)
        if st.button("Save edits"):
            edited.to_csv(LOG_FILE, index=False)
            st.success("Saved.")
        col = "correct (fill in)"
        if col in edited and edited[col].astype(str).str.lower().isin(["y", "n"]).any():
            marked = edited[edited[col].astype(str).str.lower().isin(["y", "n"])]
            acc = (marked[col].astype(str).str.lower() == "y").mean() * 100
            st.metric("Accuracy on marked tests (type y or n in the column)", f"{acc:.0f}%")
    else:
        st.info("No tests logged yet.")


