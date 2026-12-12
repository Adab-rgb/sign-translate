"""
Sign language -> text demo with a choice of AI provider:
  - Gemini  : accepts video directly
  - ChatGPT : image-only API, so we sample frames from the clip
  - Claude  : image-only API, so we sample frames from the clip
Every test is logged to test_log.csv so providers can be compared in the report.

Setup:
    pip install -r requirements.txt
    Keys (set whichever providers you want to use), in .streamlit/secrets.toml or env vars:
        GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY
    streamlit run app.py
"""

import base64
import os
import tempfile
import time
from datetime import datetime

import cv2
import pandas as pd
import streamlit as st

# Model names change often. Edit these defaults, or type another name in the sidebar.
PROVIDERS = {
    "Gemini": {"env": "GEMINI_API_KEY", "model": "gemini-3.5-flash-lite", "input": "video"},
    "ChatGPT (OpenAI)": {"env": "OPENAI_API_KEY", "model": "gpt-5.6-terra", "input": "frames"},
    "Claude (Anthropic)": {"env": "ANTHROPIC_API_KEY", "model": "claude-sonnet-5-5", "input": "frames"},
}
CLAUDE_MAX_IMAGES = 100  # per-request image cap on the Claude API
LOG_FILE = "test_log.csv"

PROMPT = """{intro}
Task: transcribe what is being signed into English.

Rules:
- Describe only what you can actually see. Do NOT guess to produce a fluent sentence.
{frame_rule}- If the signing is fingerspelled, list the letters you see in order.
- If a sign is unclear, write [unclear] in its place.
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
CONFIDENCE: <low/medium/high>
NOTES: <one line on what made it hard>
"""

st.set_page_config(page_title="Sign Language -> Text", layout="wide")
st.title("Sign Language to Text: multi-model demo")
st.caption("Research demo. Outputs are unreliable by design; that is what we are measuring.")


def get_default_key(env_name: str) -> str:
    """Default keys live in .streamlit/secrets.toml or environment variables, never in code."""
    try:
        return st.secrets[env_name]
    except Exception:
        return os.getenv(env_name, "")


with st.sidebar:
    provider = st.selectbox("AI model provider", list(PROVIDERS))
    cfg = PROVIDERS[provider]
    key_input = st.text_input(
        f"{provider} API key (optional)",
        type="password",
        key=f"key_{provider}",
        help="Leave blank to use the default key configured for this app.",
    )
    api_key = key_input.strip() or get_default_key(cfg["env"])
    model = st.text_input("Model", value=cfg["model"], key=f"model_{provider}")
    language = st.selectbox("Sign language", ["American Sign Language (ASL)", "Indian Sign Language (ISL)"])
    test_type = st.selectbox("Test type", ["Fingerspelling", "Isolated word", "Short phrase", "Sentence"])
    if cfg["input"] == "frames":
        st.markdown("**Frame sampling** (this provider can't take video)")
        rate = st.slider("Frames per second to sample", 1, 6, 3,
                         help="Signs are fast. Higher = more detail but more cost and slower.")
        max_frames = st.slider("Max frames per clip", 10, 120, 60,
                               help="Hard cap so long clips don't get too expensive.")
        if provider.startswith("Claude"):
            max_frames = min(max_frames, CLAUDE_MAX_IMAGES)
    else:
        rate, max_frames = 0, 0
        st.caption("Gemini receives the full video, so motion is preserved.")

tab_upload, tab_record, tab_log = st.tabs(["Upload clip", "Record from webcam", "Results log"])


def record_webcam(seconds: int) -> str | None:
    """Record from the default webcam. Works only when Streamlit runs on your own machine."""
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


def extract_frames(video_path: str, per_second: int, cap_frames: int, width: int = 768):
    """Return ([(timestamp_seconds, base64_jpeg), ...], duration_seconds)."""
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    if total <= 0:
        cap.release()
        return [], 0.0
    duration = total / fps
    n = max(1, min(cap_frames, int(duration * per_second)))
    indices = [int(i * total / n) for i in range(n)]
    frames = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        if w > width:
            frame = cv2.resize(frame, (width, int(h * width / w)))
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            frames.append((idx / fps, base64.b64encode(buf).decode()))
    cap.release()
    return frames, duration


def ts(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


def ask_gemini(video_path: str) -> str:
    from google import genai

    prompt = PROMPT.format(
        intro=f"You are analysing a video of a person (or people) using {language}.",
        frame_rule="",
    )
    client = genai.Client(api_key=api_key)
    uploaded = client.files.upload(file=video_path)
    while uploaded.state.name == "PROCESSING":  # wait for server-side video processing
        time.sleep(2)
        uploaded = client.files.get(name=uploaded.name)
    if uploaded.state.name != "ACTIVE":
        raise RuntimeError(f"File processing failed: {uploaded.state.name}")
    resp = client.models.generate_content(model=model, contents=[uploaded, prompt])
    return resp.text


def ask_frame_model(video_path: str) -> tuple[str, int]:
    frames, duration = extract_frames(video_path, rate, max_frames)
    if not frames:
        raise RuntimeError("Could not read any frames from this video.")
    prompt = PROMPT.format(
        intro=(f"You are analysing {len(frames)} still frames sampled in order from a "
               f"{duration:.0f}-second video of a person (or people) using {language}. "
               "Each frame is preceded by its timestamp."),
        frame_rule=("- Signs involve motion and you only have still frames, so if a sign cannot "
                    "be identified from the frames, write [unclear] in its place.\n"),
    )
    if provider.startswith("ChatGPT"):
        from openai import OpenAI

        content = [{"type": "input_text", "text": prompt}]
        for t, b64 in frames:
            content.append({"type": "input_text", "text": f"Frame at {ts(t)}"})
            content.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}"})
        client = OpenAI(api_key=api_key)
        resp = client.responses.create(model=model, input=[{"role": "user", "content": content}])
        return resp.output_text, len(frames)

    import anthropic

    content = [{"type": "text", "text": prompt}]
    for t, b64 in frames:
        content.append({"type": "text", "text": f"Frame at {ts(t)}"})
        content.append({"type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}})
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=2000,
        messages=[{"role": "user", "content": content}],
    )
    return "".join(b.text for b in resp.content if b.type == "text"), len(frames)


def run_test(video_path: str, expected: str):
    if not api_key:
        st.error(f"No {provider} API key found. Paste one in the sidebar, or set {cfg['env']} in "
                 ".streamlit/secrets.toml or as an environment variable.")
        return
    st.video(video_path)
    with st.spinner(f"Sending to {provider}..."):
        start = time.time()
        try:
            if cfg["input"] == "video":
                output, n_frames = ask_gemini(video_path), "video"
            else:
                output, n_frames = ask_frame_model(video_path)
        except ImportError as e:
            st.error(f"Missing package: {e}. Run: pip install -r requirements.txt")
            return
        except Exception as e:  # show API errors (quota, bad model name, etc.)
            st.error(f"API error: {e}")
            return
        latency = round(time.time() - start, 1)
    st.subheader(f"{provider} output")
    st.code(output)
    st.caption(f"Latency: {latency}s | Input: {n_frames if n_frames == 'video' else f'{n_frames} frames'}")

    row = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "provider": provider,
        "model": model,
        "language": language,
        "test_type": test_type,
        "input": n_frames,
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
        if col in edited:
            marked = edited[edited[col].astype(str).str.lower().isin(["y", "n"])].copy()
            if not marked.empty:
                marked["ok"] = marked[col].astype(str).str.lower() == "y"
                st.metric("Overall accuracy on marked tests", f"{marked['ok'].mean() * 100:.0f}%")
                if "provider" in marked:
                    st.caption("Accuracy by provider (type y or n in the 'correct' column)")
                    st.dataframe(
                        marked.groupby("provider")["ok"].agg(tests="count", accuracy="mean")
                        .assign(accuracy=lambda d: (d["accuracy"] * 100).round(0)),
                        use_container_width=True,
                    )
    else:
        st.info("No tests logged yet.")