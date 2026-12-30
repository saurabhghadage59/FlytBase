"""SQLite FTS5 per-video keyword search over indexed frame objects."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any

from sentinel.app.config import PROJECT_ROOT

DEFAULT_SEARCH_DB = PROJECT_ROOT / "data" / "processing" / "frame_search.db"

SYNONYM_MAP: dict[str, str] = {
    "man": "person",
    "men": "person",
    "woman": "person",
    "women": "person",
    "pedestrian": "person",
    "pedestrians": "person",
    "people": "person",
    "persons": "person",
    "human": "person",
    "motorcycle": "bike",
    "motorcycles": "bike",
    "motorbike": "bike",
    "motorbikes": "bike",
    "motor": "bike",
    "bikes": "bike",
    "bicycles": "bicycle",
    "cars": "car",
    "sedan": "car",
    "suv": "car",
    "vans": "van",
    "trucks": "truck",
    "lorry": "truck",
    "lorries": "truck",
    "buses": "bus",
    "walking": "walk",
    "running": "run",
    "standing": "stand",
    "moving": "move",
}

TIME_RANGE_RE = re.compile(r"(\d{1,2}:\d{2}(?:\.\d+)?)\s*(?:-|to)\s*(\d{1,2}:\d{2}(?:\.\d+)?)")


def _parse_mmss(ts: str) -> float:
    parts = ts.strip().split(":")
    return int(parts[0]) * 60 + float(parts[1])


def normalize_token(tok: str) -> str:
    """Lowercase, strip punctuation, normalize synonyms and simple English plurals."""
    cleaned = re.sub(r"[^a-z0-9_#]+", "", tok.lower()).lstrip("#")
    if not cleaned:
        return ""
    if cleaned in SYNONYM_MAP:
        return SYNONYM_MAP[cleaned]
    if len(cleaned) > 3 and cleaned.endswith("s") and not cleaned.endswith("ss"):
        singular = cleaned[:-1]
        return SYNONYM_MAP.get(singular, singular)
    return cleaned


def _init_fts_db(db_path: Path | str = DEFAULT_SEARCH_DB) -> sqlite3.Connection:
    p = Path(db_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS frame_objects_fts USING fts5(
            video_id UNINDEXED,
            run_id UNINDEXED,
            frame_id,
            time_str,
            time_seconds UNINDEXED,
            track_id,
            object_class,
            colour,
            activity,
            description,
            thumbnail_url UNINDEXED,
            search_tokens
        );
        """
    )
    conn.commit()
    return conn


def index_video_frames_fts(
    video_id: str,
    run_id: str,
    frame_index: list[dict[str, Any]],
    activity_log: list[dict[str, Any]],
    *,
    alerts: list[dict[str, Any]] | None = None,
    db_path: Path | str = DEFAULT_SEARCH_DB,
) -> int:
    """Replace and index all frame-object rows for ``video_id`` in SQLite FTS5."""
    act_by_tid = {str(r["track_id"]): r for r in activity_log}
    conn = _init_fts_db(db_path)
    try:
        conn.execute("DELETE FROM frame_objects_fts WHERE video_id = ?;", (video_id,))
        inserted = 0
        for fr in frame_index:
            fid = str(fr["frame_id"])
            tstr = str(fr["time"])
            tsec = float(fr.get("time_seconds", 0.0))
            thumb = str(fr.get("thumbnail_url") or "")
            for obj in fr.get("objects") or []:
                tid = str(obj["track_id"])
                rec = act_by_tid.get(tid, {})
                ocls = str(obj.get("type") or rec.get("type") or "unknown")
                col = str(obj.get("colour") or rec.get("colour") or "unclear")
                act = str(obj.get("activity") or rec.get("activity") or "unknown")
                desc = str(rec.get("description") or "unclear")

                raw_words = re.findall(
                    r"[a-zA-Z0-9_#]+",
                    f"{fid} {tstr} {tid} {ocls} {col} {act} {desc}",
                )
                norm_words = [normalize_token(w) for w in raw_words]
                # Include both raw lowercase and normalized tokens so exact + synonym match
                token_bag = " ".join(
                    dict.fromkeys([w.lower().lstrip("#") for w in raw_words if w] + [n for n in norm_words if n])
                )
                conn.execute(
                    """
                    INSERT INTO frame_objects_fts (
                        video_id, run_id, frame_id, time_str, time_seconds,
                        track_id, object_class, colour, activity, description,
                        thumbnail_url, search_tokens
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (video_id, run_id, fid, tstr, tsec, tid, ocls, col, act, desc, thumb, token_bag),
                )
                inserted += 1

        fr_by_fid = {str(fr["frame_id"]): fr for fr in frame_index}
        for al in alerts or []:
            fids = al.get("frame_ids") or []
            rep_fid = str(fids[0]) if fids else (str(frame_index[0]["frame_id"]) if frame_index else "F0001")
            fr = fr_by_fid.get(rep_fid, {})
            tstr = str(al.get("first_seen") or fr.get("time") or "00:00.0")
            tsec = float(al.get("time_seconds") or fr.get("time_seconds") or 0.0)
            thumb = str(fr.get("thumbnail_url") or al.get("snapshot_url") or al.get("best_snapshot") or "")
            aid = str(al.get("alert_id") or "INC-1")
            reason = str(al.get("reason") or "")
            rule_s = str(al.get("rule") or "")
            act_s = "group running" if "D" in rule_s else f"rule {rule_s.lower()}"
            raw_words = re.findall(r"[a-zA-Z0-9_#]+", f"{aid} incident {act_s} {reason} {tstr}")
            norm_words = [normalize_token(w) for w in raw_words]
            token_bag = " ".join(
                dict.fromkeys([w.lower().lstrip("#") for w in raw_words if w] + [n for n in norm_words if n])
            )
            conn.execute(
                """
                INSERT INTO frame_objects_fts (
                    video_id, run_id, frame_id, time_str, time_seconds,
                    track_id, object_class, colour, activity, description,
                    thumbnail_url, search_tokens
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (video_id, run_id, rep_fid, tstr, tsec, aid, "incident", "unclear", act_s, reason, thumb, token_bag),
            )
            inserted += 1
        conn.commit()
        return inserted
    finally:
        conn.close()


def search_video_frames_fts(
    video_id: str,
    query: str,
    *,
    db_path: Path | str = DEFAULT_SEARCH_DB,
) -> dict[str, Any]:
    """Search indexed objects for ``video_id`` requiring ALL keywords to match the same object."""
    q_raw = (query or "").strip()
    if not q_raw:
        return {"video_id": video_id, "query": q_raw, "matches": [], "message": "Enter keywords to search."}

    time_range: tuple[float, float] | None = None
    q_without_time = q_raw
    m = TIME_RANGE_RE.search(q_raw)
    if m:
        time_range = (_parse_mmss(m.group(1)), _parse_mmss(m.group(2)))
        q_without_time = (q_raw[: m.start()] + " " + q_raw[m.end() :]).strip()

    raw_terms = [t for t in re.findall(r"[a-zA-Z0-9_#.:-]+", q_without_time) if t.strip()]
    norm_terms = [normalize_token(t) for t in raw_terms]
    norm_terms = [t for t in norm_terms if t]

    conn = _init_fts_db(db_path)
    try:
        sql = "SELECT * FROM frame_objects_fts WHERE video_id = ?"
        params: list[Any] = [video_id]
        if norm_terms:
            fts_expr = " AND ".join(f'"{t}"' for t in norm_terms)
            sql += " AND search_tokens MATCH ?"
            params.append(fts_expr)
        if time_range is not None:
            sql += " AND time_seconds >= ? AND time_seconds <= ?"
            params.extend([min(time_range), max(time_range)])
        sql += " ORDER BY time_seconds ASC, frame_id ASC;"

        rows = conn.execute(sql, params).fetchall()
        # Deduplicate per frame_id while keeping all matched objects' reasons
        by_frame: dict[str, dict[str, Any]] = {}
        for r in rows:
            fid = r["frame_id"]
            why = (
                f"Track #{r['track_id']} ({r['colour']} {r['object_class']}, {r['activity']}) "
                f"matched: {', '.join(raw_terms) if raw_terms else r['time_str']}"
            )
            if fid not in by_frame:
                by_frame[fid] = {
                    "video_id": r["video_id"],
                    "frame_id": fid,
                    "time": r["time_str"],
                    "time_seconds": float(r["time_seconds"]),
                    "thumbnail_url": r["thumbnail_url"],
                    "matched_words": raw_terms + ([f"{m.group(1)}-{m.group(2)}"] if m else []),
                    "why_matched": [why],
                }
            else:
                by_frame[fid]["why_matched"].append(why)

        matches = [
            {**v, "why_matched": " | ".join(v["why_matched"])}
            for v in by_frame.values()
        ]
        msg = (
            f"Found {len(matches)} matching frame(s)."
            if matches
            else f"No matching frames found for '{q_raw}'."
        )
        return {"video_id": video_id, "query": q_raw, "matches": matches, "message": msg}
    finally:
        conn.close()
