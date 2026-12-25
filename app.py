"""Upload page. Start it with: streamlit run app.py"""
import tempfile
from pathlib import Path

import streamlit as st

from swim_analyzer.analyze import overall_error
from swim_analyzer.cli import run
from swim_analyzer.pose import MODELS
from swim_analyzer.rules import VIEWS

TYPES = ["mp4", "mov", "avi", "mkv", "m4v"]
st.set_page_config(page_title="Swim analyzer", layout="wide")
st.title("Swim analyzer")
st.write("Add a freestyle clip for each camera angle you have. One is enough to start; the side view shows the most.")

work = Path(st.session_state.setdefault("work", tempfile.mkdtemp(prefix="swim-")))


def save(upload, name):
    path = work / f"{name}-{upload.file_id}{Path(upload.name).suffix}"
    if not path.exists():
        path.write_bytes(upload.getbuffer())
    return str(path)


views = {}
for column, view in zip(st.columns(4), VIEWS):
    upload = column.file_uploader(f"{view.capitalize()} view", TYPES, key=view)
    if upload:
        views[view] = save(upload, view)

left, middle, right = st.columns(3)
start = left.number_input("Start (seconds)", 0.0, step=1.0)
end = middle.number_input("End (seconds, 0 for the whole clip)", 0.0, step=1.0)
quality = right.selectbox("Accuracy", list(MODELS), index=1, help="'best' takes about three times as long as 'balanced'")

with st.expander("Compare with another swimmer"):
    link = st.text_input("YouTube link")
    pro_upload = st.file_uploader("or a file", TYPES, key="reference")
    a, b, c, d = st.columns(4)
    pro_view = a.selectbox("Filmed from", list(VIEWS))
    pro_start = b.number_input("From (seconds)", 0.0, step=1.0)
    pro_end = c.number_input("To (seconds, 0 for the end)", 0.0, step=1.0)
    pro_speed = d.number_input("Playback speed (0.25 for 4x slow motion)", 0.05, 1.0, 1.0)

if st.button("Analyze", type="primary", disabled=not views):
    bar = st.progress(0.0, "Starting")
    reference = save(pro_upload, "reference") if pro_upload else link.strip() or None
    out = work / "results"
    try:
        clips, page = run(views, out, reference, pro_view if reference else None, start, end or None, 1.0,
                          pro_start, pro_end or None, pro_speed, quality,
                          progress=lambda name: lambda done: bar.progress(done, f"Following the swimmer: {name}"))
    except Exception as problem:  # shown to the person rather than a stack trace
        bar.empty()
        st.error(f"That did not work: {problem}")
    else:
        bar.empty()
        st.session_state["result"] = (page.read_text(encoding="utf-8"), overall_error(clips),
                                      [str(p) for p in sorted(out.glob("annotated_*.mp4"))
                                       if any(p.stem == f"annotated_{v}" for v in views)])

if "result" in st.session_state:
    html, error, videos = st.session_state["result"]
    st.download_button("Download report", html, "swim-report.html", "text/html")
    for path in videos:
        st.video(path)
    # The page cannot reach files on disk, so the videos are shown above instead.
    st.iframe(html.replace("<video ", "<video hidden "), height=1400)
