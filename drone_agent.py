"""Simple Drone Security Analyst Agent (Python + SQLite, no scores/escalation/YOLO)."""

from __future__ import annotations

import base64
import json
import logging
import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import requests
from dotenv import load_dotenv

logger = logging.getLogger("drone_agent")

DEFAULT_DB_PATH = Path(__file__).parent / "data" / "simple_drone_agent.db"
DEFAULT_FRAMES_PATH = Path(__file__).parent / "data" / "simulated_frames_20.json"

COLOURS = ("blue", "red", "white", "black", "silver", "green", "dark", "grey", "gray", "yellow")
VEHICLE_WORDS = ("ford f150", "truck", "pickup", "van", "sedan", "suv", "car", "forklift", "vehicle")
ACTIVITIES = (
    "loitering",
    "entering",
    "exiting",
    "departing",
    "parked",
    "standing",
    "walking",
    "moving",
    "inspecting",
    "spotted",
    "clear",
)


@dataclass
class FrameAnalysis:
    """Extracted structured fields and which analyzer produced them."""

    obj: str
    colour: str
    activity: str
    location: str
    vehicle_label: str
    analyzer_used: str


def _get_vlm_key() -> tuple[str, str, str]:
    """Return configured VLM API key, model name, and base URL from .env."""
    load_dotenv(Path(__file__).parent / ".env", override=False)
    key = (
        os.getenv("SENTINEL_VLM_API_KEY", "").strip()
        or os.getenv("GEMINI_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
    model = os.getenv("SENTINEL_VLM_MODEL", "gemini-3.5-flash-lite").strip()
    base_url = (
        os.getenv(
            "SENTINEL_VLM_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai",
        )
        .strip()
        .rstrip("/")
    )
    return key, model, base_url


def extract_video_frames(
    video_path: Path | str,
    interval_seconds: float = 3.0,
    max_frames: int = 10,
) -> list[tuple[int, float, bytes]]:
    """Sample up to ``max_frames`` JPEG frames every ``interval_seconds`` from a video.

    Args:
        video_path: Path to the uploaded video file.
        interval_seconds: Seconds between sampled frames (default 3.0).
        max_frames: Maximum number of frames to extract (default 10).

    Returns:
        List of ``(sample_index, timestamp_offset_seconds, jpeg_bytes)`` tuples.

    Raises:
        ValueError: If the video cannot be opened or contains no readable frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {Path(video_path).name}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0:
            fps = 30.0
        step = max(1, int(round(fps * interval_seconds)))
        samples: list[tuple[int, float, bytes]] = []
        frame_idx = 0
        while len(samples) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                encoded_ok, buf = cv2.imencode(".jpg", frame)
                if encoded_ok:
                    samples.append((len(samples), frame_idx / fps, buf.tobytes()))
            frame_idx += 1
        if not samples:
            raise ValueError("Video contained no readable frames.")
        return samples
    finally:
        cap.release()


def analyze_video_frame_vlm(
    jpeg_bytes: bytes,
    location: str,
) -> tuple[FrameAnalysis, str]:
    """Send one JPEG frame to the vision model from .env and parse strict JSON.

    Args:
        jpeg_bytes: Encoded JPEG image bytes.
        location: User-supplied location string.

    Returns:
        Tuple of ``(FrameAnalysis, one_line_description)``.

    Raises:
        RuntimeError: If no API key is configured or the vision API call fails.
    """
    key, model, base_url = _get_vlm_key()
    if not key:
        raise RuntimeError(
            "Vision API key is not configured in .env (set SENTINEL_VLM_API_KEY)."
        )

    b64 = base64.b64encode(jpeg_bytes).decode("ascii")
    prompt = (
        "Inspect this drone/security video frame and return ONLY a JSON object with keys: "
        '"objects" (list of strings, e.g. ["person"], ["truck"], or ["unknown"]), '
        '"colour" (primary object colour or "unknown" when unclear), '
        '"activity" (brief activity like "loitering", "walking", "parked", "entering", or "unknown" when unclear), '
        '"description" (one-line factual description, or "unknown" when unclear). '
        "Never guess make, model, or identity when unclear."
    )
    try:
        resp = requests.post(
            f"{base_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "temperature": 0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                            },
                        ],
                    }
                ],
            },
            timeout=25,
        )
        resp.raise_for_status()
        raw_content = resp.json()["choices"][0]["message"]["content"]
        data = json.loads(raw_content)
        if not isinstance(data, dict):
            raise ValueError("Vision API did not return a JSON object.")
    except Exception as exc:
        logger.warning("Vision API request failed: %s", exc)
        raise RuntimeError(f"Vision API error: {exc}") from exc

    raw_objs = data.get("objects", "unknown")
    if isinstance(raw_objs, list):
        cleaned_objs = [str(o).strip().lower() for o in raw_objs if str(o).strip()]
        primary_obj = cleaned_objs[0] if cleaned_objs else "unknown"
    else:
        primary_obj = str(raw_objs or "unknown").strip().lower() or "unknown"

    colour = str(data.get("colour") or "unknown").strip().lower() or "unknown"
    activity = str(data.get("activity") or "unknown").strip().lower() or "unknown"
    one_line = str(data.get("description") or "unknown").strip() or "unknown"

    if primary_obj in VEHICLE_WORDS:
        vehicle_label = (
            f"{colour.title()} {primary_obj}".strip()
            if colour != "unknown"
            else primary_obj.title()
        )
    else:
        vehicle_label = ""

    analysis = FrameAnalysis(
        obj=primary_obj,
        colour=colour,
        activity=activity,
        location=location.strip().lower(),
        vehicle_label=vehicle_label,
        analyzer_used=f"VLM ({model})",
    )
    return analysis, one_line


def _offset_hhmm(start_hhmm: str, offset_seconds: float) -> str:
    """Add ``offset_seconds`` to an ``HH:MM`` string, wrapping at 24h."""
    hh, mm = (int(x) for x in start_hhmm.split(":"))
    total_mins = (hh * 60 + mm + int(round(offset_seconds / 60.0))) % (24 * 60)
    return f"{total_mins // 60:02d}:{total_mins % 60:02d}"


def process_video_upload(
    conn: sqlite3.Connection,
    video_path: Path | str,
    start_time_hhmm: str,
    location: str,
    *,
    x: float = 0.0,
    y: float = 0.0,
    altitude: float = 25.0,
    interval_seconds: float = 3.0,
    max_frames: int = 10,
) -> dict[str, Any]:
    """Sample frames every 3s (max 10), analyze via VLM, and ingest into the same index/rules.

    Args:
        conn: Open SQLite connection.
        video_path: Path to the uploaded video.
        start_time_hhmm: User-supplied start time in ``HH:MM`` format.
        location: User-supplied location label.
        x: Optional X coordinate (default 0.0).
        y: Optional Y coordinate (default 0.0).
        altitude: Optional altitude in meters (default 25.0).
        interval_seconds: Frame sampling interval in seconds (default 3.0).
        max_frames: Maximum sampled frames (default 10).

    Returns:
        Dict with ``extracted``, ``ingested``, and ``errors`` lists.
    """
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", start_time_hhmm.strip()):
        raise ValueError("Time must be in HH:MM 24-hour format (e.g. 12:30 or 23:45).")
    if not location.strip():
        raise ValueError("Location is required.")

    samples = extract_video_frames(
        video_path, interval_seconds=interval_seconds, max_frames=max_frames
    )
    existing_count = conn.execute("SELECT COUNT(*) FROM frames;").fetchone()[0]
    ingested: list[dict[str, Any]] = []
    errors: list[str] = []

    for idx, offset_sec, jpeg_bytes in samples:
        try:
            analysis, one_line = analyze_video_frame_vlm(jpeg_bytes, location)
        except Exception as exc:
            errors.append(f"Sample #{idx + 1} (+{offset_sec:.1f}s): {exc}")
            continue

        fid = f"VF{existing_count + idx + 1:02d}"
        frame_time = _offset_hhmm(start_time_hhmm.strip(), offset_sec)
        res = ingest_frame(
            conn,
            {
                "frame_id": fid,
                "time": frame_time,
                "location": location.strip(),
                "x": x,
                "y": y,
                "altitude": altitude,
                "description": one_line,
            },
            analysis=analysis,
        )
        ingested.append({**res, "time": frame_time, "description": one_line})

    return {"extracted": len(samples), "ingested": ingested, "errors": errors}


def _get_llm_key() -> tuple[str, str, str]:
    load_dotenv(Path(__file__).parent / ".env", override=False)
    key = (
        os.getenv("SENTINEL_LLM_API_KEY", "").strip()
        or os.getenv("OPENAI_API_KEY", "").strip()
    )
    model = os.getenv("SENTINEL_LLM_MODEL", "gpt-4o-mini").strip()
    base_url = os.getenv("SENTINEL_LLM_BASE_URL", "https://api.openai.com/v1").strip().rstrip("/")
    return key, model, base_url


def analyze_frame(description: str, location: str) -> FrameAnalysis:
    """Extract object, colour, activity, and location using LLM if key in .env, else simple parser."""
    key, model, base_url = _get_llm_key()
    if key:
        try:
            resp = requests.post(
                f"{base_url}/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Extract JSON with keys: obj, colour, activity, location, vehicle_label. "
                                "Use 'unknown' if unclear."
                            ),
                        },
                        {
                            "role": "user",
                            "content": f"Description: {description}\nTelemetry location: {location}",
                        },
                    ],
                },
                timeout=15,
            )
            resp.raise_for_status()
            data = json.loads(resp.json()["choices"][0]["message"]["content"])
            llm_obj = str(data.get("obj") or "unknown").lower()
            llm_colour = str(data.get("colour") or "unknown").lower()
            llm_vlabel = str(data.get("vehicle_label") or "").strip()
            if llm_vlabel and llm_colour != "unknown" and llm_colour not in llm_vlabel.lower():
                llm_vlabel = f"{llm_colour.title()} {llm_vlabel}"
            return FrameAnalysis(
                obj=llm_obj,
                colour=llm_colour,
                activity=str(data.get("activity") or "spotted").lower(),
                location=str(data.get("location") or location).lower(),
                vehicle_label=llm_vlabel,
                analyzer_used=f"LLM ({model})",
            )
        except Exception:
            pass

    text = description.lower().strip()
    colour = next((c for c in COLOURS if re.search(rf"\b{re.escape(c)}\b", text)), "unknown")

    if "person" in text:
        obj = "person"
    elif "ford f150" in text:
        obj = "truck"
    else:
        obj = next((v for v in VEHICLE_WORDS if re.search(rf"\b{re.escape(v)}\b", text)), "none" if "clear" in text else "unknown")

    activity = next((a for a in ACTIVITIES if re.search(rf"\b{re.escape(a)}\b", text)), "spotted")
    if obj == "truck" and "ford f150" in text:
        vehicle_label = f"{colour.title()} Ford F150".strip() if colour != "unknown" else "Ford F150"
    elif obj in VEHICLE_WORDS:
        vehicle_label = f"{colour.title()} {obj}".strip() if colour != "unknown" else obj.title()
    else:
        vehicle_label = ""

    return FrameAnalysis(
        obj=obj,
        colour=colour,
        activity=activity,
        location=location.strip().lower(),
        vehicle_label=vehicle_label,
        analyzer_used="Simple Parser (no API key)",
    )


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Initialize SQLite tables for frames and alerts."""
    target = Path(db_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS frames (
            frame_id TEXT PRIMARY KEY,
            time_hhmm TEXT NOT NULL,
            location TEXT NOT NULL,
            x REAL NOT NULL,
            y REAL NOT NULL,
            altitude REAL NOT NULL,
            description TEXT NOT NULL,
            obj TEXT NOT NULL,
            colour TEXT NOT NULL,
            activity TEXT NOT NULL,
            vehicle_label TEXT NOT NULL DEFAULT '',
            analyzer_used TEXT NOT NULL,
            log_line TEXT NOT NULL
        );
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS alerts (
            alert_id TEXT PRIMARY KEY,
            frame_id TEXT NOT NULL,
            rule_name TEXT NOT NULL,
            reason TEXT NOT NULL,
            recommended_action TEXT NOT NULL
        );
        """
    )
    conn.commit()
    return conn


def _is_night_time(hhmm: str) -> bool:
    """Return True if time is between 22:00 and 06:00."""
    hh, mm = (int(x) for x in hhmm.split(":"))
    mins = hh * 60 + mm
    return mins >= 22 * 60 or mins < 6 * 60


def ingest_frame(
    conn: sqlite3.Connection,
    frame: dict[str, Any],
    analysis: FrameAnalysis | None = None,
) -> dict[str, Any]:
    """Analyze, log with history, store in SQLite, and evaluate the 3 alert rules."""
    fid = str(frame["frame_id"])
    hhmm = str(frame["time"])
    loc = str(frame["location"]).strip()
    x = float(frame["x"])
    y = float(frame["y"])
    alt = float(frame["altitude"])
    desc = str(frame["description"]).strip()

    if analysis is None:
        analysis = analyze_frame(desc, loc)

    # Count prior appearances of the same vehicle today for history note
    history_note = ""
    if analysis.vehicle_label:
        prior = conn.execute(
            "SELECT COUNT(*) AS c FROM frames WHERE vehicle_label = ? AND frame_id != ?;",
            (analysis.vehicle_label, fid),
        ).fetchone()["c"]
        total_today = int(prior) + 1
        if total_today == 2:
            history_note = " (entered twice today)"
        elif total_today >= 3:
            history_note = f" (entered {total_today} times today)"
        subject = analysis.vehicle_label
    else:
        subject = analysis.obj.capitalize() if analysis.obj != "none" else "Scene clear"

    log_line = f"{subject} spotted at {loc}, {hhmm}.{history_note}" if analysis.obj != "none" else f"Scene clear at {loc}, {hhmm}."

    conn.execute(
        """
        INSERT OR REPLACE INTO frames (
            frame_id, time_hhmm, location, x, y, altitude, description,
            obj, colour, activity, vehicle_label, analyzer_used, log_line
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """,
        (
            fid, hhmm, loc.lower(), x, y, alt, desc,
            analysis.obj, analysis.colour, analysis.activity,
            analysis.vehicle_label, analysis.analyzer_used, log_line,
        ),
    )

    # Rule 1: Person loitering at the main gate across several frames (>= 2)
    if analysis.obj == "person" and "main gate" in loc.lower() and analysis.activity in {"loitering", "standing"}:
        loiter_cnt = conn.execute(
            "SELECT COUNT(*) AS c FROM frames WHERE obj = 'person' AND location LIKE '%main gate%' AND activity IN ('loitering', 'standing');"
        ).fetchone()["c"]
        if loiter_cnt >= 2:
            conn.execute(
                "INSERT OR IGNORE INTO alerts VALUES (?, ?, ?, ?, ?);",
                (
                    f"ALT-LOITER-{fid}",
                    fid,
                    "Person loitering at main gate",
                    f"Person remained at {loc} across {loiter_cnt} frames (latest at {hhmm}).",
                    "Review main gate frames and dispatch security check if unauthorized.",
                ),
            )

    # Rule 2: Person at a gate or restricted area between 22:00 and 06:00
    if analysis.obj == "person" and ("gate" in loc.lower() or "restricted" in loc.lower()) and _is_night_time(hhmm):
        conn.execute(
            "INSERT OR IGNORE INTO alerts VALUES (?, ?, ?, ?, ?);",
            (
                f"ALT-NIGHT-{fid}",
                fid,
                "Nighttime person at gate/restricted area",
                f"Person detected at {loc} at {hhmm} (restricted window 22:00-06:00).",
                "Verify identity via site patrol or camera feed immediately.",
            ),
        )

    # Rule 3: Same vehicle entering 3 or more times in a day
    if analysis.vehicle_label:
        veh_cnt = conn.execute(
            "SELECT COUNT(*) AS c FROM frames WHERE vehicle_label = ?;",
            (analysis.vehicle_label,),
        ).fetchone()["c"]
        if veh_cnt >= 3:
            conn.execute(
                "INSERT OR IGNORE INTO alerts VALUES (?, ?, ?, ?, ?);",
                (
                    f"ALT-REPEAT-{fid}",
                    fid,
                    "Repeat vehicle entry (3+ times)",
                    f"{analysis.vehicle_label} recorded {veh_cnt} times today (latest at {loc}, {hhmm}).",
                    "Verify vehicle authorization and check entry/exit logs.",
                ),
            )

    conn.commit()
    return {"frame_id": fid, "log_line": log_line, "analyzer_used": analysis.analyzer_used}


def load_simulated_file(conn: sqlite3.Connection, path: Path | str = DEFAULT_FRAMES_PATH) -> int:
    """Load and ingest all simulated frames from JSON."""
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    for item in items:
        ingest_frame(conn, item)
    return len(items)


def query_frames(
    conn: sqlite3.Connection,
    *,
    obj_query: str = "",
    start_time: str = "",
    end_time: str = "",
) -> list[dict[str, Any]]:
    """Query indexed frames by object keyword and/or HH:MM time range."""
    clauses: list[str] = []
    params: list[Any] = []
    if obj_query.strip():
        q = f"%{obj_query.strip().lower()}%"
        clauses.append("(LOWER(obj) LIKE ? OR LOWER(description) LIKE ? OR LOWER(vehicle_label) LIKE ?)")
        params.extend([q, q, q])
    if start_time.strip():
        clauses.append("time_hhmm >= ?")
        params.append(start_time.strip())
    if end_time.strip():
        clauses.append("time_hhmm <= ?")
        params.append(end_time.strip())
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = conn.execute(
        f"SELECT * FROM frames {where} ORDER BY frame_id ASC;", params
    ).fetchall()
    return [dict(r) for r in rows]


def one_sentence_summary(conn: sqlite3.Connection) -> str:
    """Build a single factual sentence strictly from stored SQLite data."""
    total = conn.execute("SELECT COUNT(*) AS c FROM frames;").fetchone()["c"]
    alerts = conn.execute("SELECT COUNT(*) AS c FROM alerts;").fetchone()["c"]
    objs = conn.execute(
        "SELECT obj, COUNT(*) AS c FROM frames WHERE obj != 'none' GROUP BY obj ORDER BY c DESC;"
    ).fetchall()
    obj_str = ", ".join(f"{r['c']} {r['obj']}" for r in objs) or "no objects"
    return f"Analyzed {total} frame(s) detecting {obj_str} and raised {alerts} alert(s)."


def answer_question(conn: sqlite3.Connection, question: str) -> str:
    """Answer follow-up questions strictly from stored SQLite frames and alerts."""
    q = question.lower().strip()
    if not q:
        return "Ask a question about objects, times, locations, or alerts."

    if "object" in q:
        rows = conn.execute(
            "SELECT obj, COUNT(*) AS c, GROUP_CONCAT(frame_id, ', ') AS fids FROM frames WHERE obj != 'none' GROUP BY obj;"
        ).fetchall()
        if not rows:
            return "No objects are stored in the index."
        parts = [f"{r['obj']} ({r['c']}x in {r['fids']})" for r in rows]
        return "Stored objects: " + "; ".join(parts) + "."

    if "alert" in q:
        rows = conn.execute("SELECT * FROM alerts ORDER BY frame_id;").fetchall()
        if not rows:
            return "No alerts were raised."
        return "Alerts: " + " | ".join(f"[{r['frame_id']}] {r['rule_name']}: {r['reason']}" for r in rows)

    m = re.search(r"(\d{2}:\d{2})\s*(?:to|and|-)\s*(\d{2}:\d{2})", q)
    if m:
        hits = query_frames(conn, start_time=m.group(1), end_time=m.group(2))
        if not hits:
            return f"No frames recorded between {m.group(1)} and {m.group(2)}."
        return "Frames: " + " | ".join(f"[{h['frame_id']}] {h['log_line']}" for h in hits)

    for kw in ("truck", "ford", "person", "van", "car", "sedan", "suv", "garage", "gate"):
        if kw in q:
            hits = query_frames(conn, obj_query=kw)
            if not hits:
                return f"No stored frames match '{kw}'."
            return f"Matching '{kw}': " + " | ".join(f"[{h['frame_id']}] {h['log_line']}" for h in hits)

    return "Stored data does not match that query. Try asking about objects, alerts, trucks, or a HH:MM to HH:MM range."
