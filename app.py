"""Simple Streamlit UI for the Drone Security Analyst Agent."""

from __future__ import annotations

import streamlit as st

from drone_agent import (
    DEFAULT_DB_PATH,
    DEFAULT_FRAMES_PATH,
    answer_question,
    ingest_frame,
    init_db,
    load_simulated_file,
    one_sentence_summary,
    query_frames,
)

st.set_page_config(page_title="Drone Security Analyst Agent", layout="wide")
st.title("Drone Security Analyst Agent")
st.caption("Simulated frame & telemetry analyzer (Python + Streamlit + SQLite)")

conn = init_db(DEFAULT_DB_PATH)

with st.sidebar:
    st.subheader("1. Simulated Input")
    if st.button("Load 20 Simulated Frames", use_container_width=True):
        cnt = load_simulated_file(conn, DEFAULT_FRAMES_PATH)
        st.success(f"Loaded {cnt} simulated frames.")

    if st.button("Reset Database", use_container_width=True):
        conn.execute("DELETE FROM alerts;")
        conn.execute("DELETE FROM frames;")
        conn.commit()
        st.info("Database cleared.")

    st.subheader("2. Add a Frame")
    with st.form("add_frame_form"):
        f_time = st.text_input("Time (HH:MM)", value="12:30")
        f_loc = st.text_input("Location", value="garage")
        c1, c2, c3 = st.columns(3)
        f_x = c1.number_input("X", value=45.0)
        f_y = c2.number_input("Y", value=15.0)
        f_alt = c3.number_input("Alt (m)", value=25.0)
        f_desc = st.text_input("Description", value="Blue Ford F150 at garage")
        submitted = st.form_submit_button("Add Frame", use_container_width=True)
        if submitted and f_desc.strip():
            next_idx = conn.execute("SELECT COUNT(*) FROM frames;").fetchone()[0] + 1
            res = ingest_frame(
                conn,
                {
                    "frame_id": f"F{next_idx:02d}",
                    "time": f_time,
                    "location": f_loc,
                    "x": f_x,
                    "y": f_y,
                    "altitude": f_alt,
                    "description": f_desc,
                },
            )
            st.success(f"Added {res['frame_id']} via {res['analyzer_used']}")

# Auto-seed 20 frames on first launch if empty
if conn.execute("SELECT COUNT(*) FROM frames;").fetchone()[0] == 0:
    load_simulated_file(conn, DEFAULT_FRAMES_PATH)

frames = query_frames(conn)
alerts = [dict(r) for r in conn.execute("SELECT * FROM alerts ORDER BY frame_id ASC;").fetchall()]
analyzers = sorted({f["analyzer_used"] for f in frames})

st.info(f"**Summary:** {one_sentence_summary(conn)}  \n**Analyzer used:** {', '.join(analyzers) or 'None'}")

col_logs, col_alerts = st.columns(2)
with col_logs:
    st.subheader(f"Activity Logs ({len(frames)})")
    for f in frames:
        st.write(f"**[{f['frame_id']}]** {f['log_line']} *(telemetry: x={f['x']}, y={f['y']}, alt={f['altitude']}m)*")

with col_alerts:
    st.subheader(f"Alerts ({len(alerts)})")
    if not alerts:
        st.success("No alerts raised.")
    for a in alerts:
        st.error(f"**[{a['frame_id']}] {a['rule_name']}**  \n**Reason:** {a['reason']}  \n**Recommended Action:** {a['recommended_action']}")

st.divider()
st.subheader("Searchable Frame Index")
s1, s2, s3 = st.columns([2, 1, 1])
q_obj = s1.text_input("Filter by object (e.g. truck, person, ford)", value="")
q_start = s2.text_input("Start time (HH:MM)", value="")
q_end = s3.text_input("End time (HH:MM)", value="")
filtered = query_frames(conn, obj_query=q_obj, start_time=q_start, end_time=q_end)
st.dataframe(
    [
        {
            "frame_id": r["frame_id"],
            "time": r["time_hhmm"],
            "location": r["location"],
            "object": r["obj"],
            "colour": r["colour"],
            "activity": r["activity"],
            "log": r["log_line"],
            "analyzer": r["analyzer_used"],
        }
        for r in filtered
    ],
    use_container_width=True,
)

st.subheader("Ask Follow-up Questions")
q_text = st.text_input("Question", value="What objects were in the video?")
if st.button("Ask"):
    st.write(answer_question(conn, q_text))
