"""Config-driven SPS/ECS scoring and Rules A-E for uploaded drone videos."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from sentinel.app.config import PROJECT_ROOT

VEHICLE_TYPES = {"car", "van", "truck", "bus", "bike", "bicycle"}
SEVERITY_ORDER = {"High": 0, "Medium": 1, "Low": 2}


def load_upload_alert_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load ``upload_alerts_v2`` from ``config/zones.yaml``."""
    target = config_path or (PROJECT_ROOT / "config" / "zones.yaml")
    if not target.is_file():
        return {}
    raw = yaml.safe_load(target.read_text(encoding="utf-8")) or {}
    return dict(raw.get("upload_alerts_v2") or {})


def _is_night(hhmm: str | None, start_hour: int, end_hour: int) -> bool:
    if not hhmm or hhmm.strip().lower() == "unknown" or ":" not in hhmm:
        return False
    try:
        hh = int(hhmm.strip().split(":")[0])
    except ValueError:
        return False
    if start_hour > end_hour:
        return hh >= start_hour or hh < end_hour
    return start_hour <= hh < end_hour


def compute_sps(
    *,
    duration_s: float,
    location: str,
    time_hhmm: str | None,
    visits: int,
    is_running_or_wandering: bool,
    cfg: dict[str, Any] | None = None,
) -> tuple[float, dict[str, dict[str, float]]]:
    """Compute SPS = 0.30P + 0.25Z + 0.20T + 0.15R + 0.10M (each term 0-1)."""
    c = cfg or load_upload_alert_config()
    w = c.get("sps_weights") or {"P": 0.30, "Z": 0.25, "T": 0.20, "R": 0.15, "M": 0.10}
    zs = c.get("zone_scores") or {"gate_or_restricted": 1.0, "parking": 0.5, "other": 0.2, "unknown": 0.0}
    ts = c.get("time_scores") or {"night": 1.0, "day": 0.2, "unknown": 0.0}

    p_val = min(max(0.0, float(duration_s)) / float(c.get("p_duration_cap_seconds", 30.0)), 1.0)
    loc_l = (location or "unknown").strip().lower()
    if loc_l == "unknown" or not loc_l:
        z_val = float(zs.get("unknown", 0.0))
    elif "gate" in loc_l or "restricted" in loc_l:
        z_val = float(zs.get("gate_or_restricted", 1.0))
    elif "parking" in loc_l:
        z_val = float(zs.get("parking", 0.5))
    else:
        z_val = float(zs.get("other", 0.2))

    if not time_hhmm or time_hhmm.strip().lower() == "unknown":
        t_val = float(ts.get("unknown", 0.0))
    elif _is_night(time_hhmm, int(c.get("night_start_hour", 22)), int(c.get("night_end_hour", 6))):
        t_val = float(ts.get("night", 1.0))
    else:
        t_val = float(ts.get("day", 0.2))

    r_val = min(max(0, int(visits) - 1) / float(c.get("r_visits_denom", 2.0)), 1.0)
    m_val = 1.0 if is_running_or_wandering else 0.0

    terms = {
        "P": {"value": round(p_val, 4), "weight": float(w["P"]), "contribution": round(float(w["P"]) * p_val, 4)},
        "Z": {"value": round(z_val, 4), "weight": float(w["Z"]), "contribution": round(float(w["Z"]) * z_val, 4)},
        "T": {"value": round(t_val, 4), "weight": float(w["T"]), "contribution": round(float(w["T"]) * t_val, 4)},
        "R": {"value": round(r_val, 4), "weight": float(w["R"]), "contribution": round(float(w["R"]) * r_val, 4)},
        "M": {"value": round(m_val, 4), "weight": float(w["M"]), "contribution": round(float(w["M"]) * m_val, 4)},
    }
    sps = round(sum(item["contribution"] for item in terms.values()), 4)
    return sps, terms


def compute_ecs(
    *,
    mean_conf: float,
    majority_class_share: float,
    telemetry_share: float,
    mean_box_height_px: float,
    cfg: dict[str, Any] | None = None,
) -> tuple[float, dict[str, dict[str, float]]]:
    """Compute ECS = 0.40V + 0.30C + 0.20T + 0.10Q (each term 0-1)."""
    c = cfg or load_upload_alert_config()
    w = c.get("ecs_weights") or {"V": 0.40, "C": 0.30, "T": 0.20, "Q": 0.10}

    v_val = min(max(0.0, float(mean_conf)), 1.0)
    c_val = min(max(0.0, float(majority_class_share)), 1.0)
    t_val = min(max(0.0, float(telemetry_share)), 1.0)
    q_val = min(max(0.0, float(mean_box_height_px)) / float(c.get("q_box_height_cap_px", 64.0)), 1.0)

    terms = {
        "V": {"value": round(v_val, 4), "weight": float(w["V"]), "contribution": round(float(w["V"]) * v_val, 4)},
        "C": {"value": round(c_val, 4), "weight": float(w["C"]), "contribution": round(float(w["C"]) * c_val, 4)},
        "T": {"value": round(t_val, 4), "weight": float(w["T"]), "contribution": round(float(w["T"]) * t_val, 4)},
        "Q": {"value": round(q_val, 4), "weight": float(w["Q"]), "contribution": round(float(w["Q"]) * q_val, 4)},
    }
    ecs = round(sum(item["contribution"] for item in terms.values()), 4)
    return ecs, terms


def _severity_from_sps(peak_sps: float, cfg: dict[str, Any]) -> str:
    th = cfg.get("thresholds") or {}
    if peak_sps >= float(th.get("sps_high_min", 0.60)):
        return "High"
    if peak_sps >= float(th.get("sps_medium_min", 0.40)):
        return "Medium"
    return "Low"


def evaluate_upload_alerts(
    video_id: str,
    tracks: list[dict[str, Any]],
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Rules A-E over tracked objects and apply SPS/ECS decision policy."""
    c = cfg or load_upload_alert_config()
    th = c.get("thresholds") or {}
    rcfg = c.get("rules") or {}
    ecs_weak_max = float(th.get("ecs_weak_max", 0.40))
    ecs_confirmed_min = float(th.get("ecs_confirmed_min", 0.60))

    weak_evidence_logs: list[dict[str, Any]] = []
    alerts_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}

    def _track_scores(tr: dict[str, Any]) -> tuple[float, float, float, dict[str, Any], dict[str, Any]]:
        is_rm = tr.get("movement") in {"running", "wandering"} or bool(tr.get("is_wandering"))
        sps, sps_terms = compute_sps(
            duration_s=float(tr.get("duration", 0.0)),
            location=str(tr.get("location", "unknown")),
            time_hhmm=tr.get("start_time"),
            visits=int(tr.get("visits", 1)),
            is_running_or_wandering=is_rm,
            cfg=c,
        )
        hist = tr.get("score_history") or []
        peak_sps = max([sps] + [float(h.get("sps", 0.0)) for h in hist])

        supplied = sum(
            1
            for val in (tr.get("start_time"), tr.get("location"), tr.get("altitude"))
            if val and str(val).strip().lower() != "unknown"
        )
        t_share = tr.get("telemetry_share") if tr.get("telemetry_share") is not None else (supplied / 3.0)
        ecs, ecs_terms = compute_ecs(
            mean_conf=float(tr.get("mean_confidence", 0.0)),
            majority_class_share=float(tr.get("majority_class_share", 1.0)),
            telemetry_share=float(t_share),
            mean_box_height_px=float(tr.get("mean_box_height", 0.0)),
            cfg=c,
        )
        return sps, peak_sps, ecs, sps_terms, ecs_terms

    def _record_alert(
        *,
        rule: str,
        obj_key: str,
        track_ids: list[str],
        obj_label: str,
        colour: str,
        first_seen: str,
        last_seen: str,
        frame_ids: list[str],
        snapshot: str | None,
        cur_sps: float,
        peak_sps: float,
        ecs: float,
        sps_terms: dict[str, Any],
        ecs_terms: dict[str, Any],
        reason: str,
        recommended_action: str,
        force_review: bool = False,
    ) -> None:
        if ecs < ecs_weak_max:
            weak_evidence_logs.append(
                {"video_id": video_id, "rule": rule, "object_key": obj_key, "ecs": ecs, "reason": "weak evidence"}
            )
            return
        status = "needs review" if (force_review or ecs < ecs_confirmed_min) else "confirmed"
        sev = _severity_from_sps(peak_sps, c)
        key = (video_id, rule, obj_key)
        if key not in alerts_by_key:
            alerts_by_key[key] = {
                "alert_id": f"ALT-{video_id}-{rule}-{obj_key}",
                "video_id": video_id,
                "rule": rule,
                "rules_fired": [rule],
                "object_key": obj_key,
                "track_ids": track_ids,
                "object_class": obj_label,
                "colour": colour,
                "first_seen": first_seen,
                "last_seen": last_seen,
                "time_range": f"{first_seen} -> {last_seen}",
                "frame_ids": list(dict.fromkeys(frame_ids)),
                "best_snapshot": snapshot,
                "current_sps": round(cur_sps, 4),
                "peak_sps": round(peak_sps, 4),
                "sps": round(peak_sps, 4),
                "ecs": round(ecs, 4),
                "sps_terms": sps_terms,
                "ecs_terms": ecs_terms,
                "severity": sev,
                "status": status,
                "needs_review": status == "needs review",
                "reason": reason,
                "recommended_action": recommended_action,
            }
        else:
            ex = alerts_by_key[key]
            ex["last_seen"] = last_seen
            ex["time_range"] = f"{ex['first_seen']} -> {last_seen}"
            ex["current_sps"] = round(cur_sps, 4)
            ex["peak_sps"] = round(max(ex["peak_sps"], peak_sps), 4)
            ex["sps"] = ex["peak_sps"]
            ex["severity"] = _severity_from_sps(ex["peak_sps"], c)
            ex["frame_ids"] = list(dict.fromkeys(ex["frame_ids"] + frame_ids))
            if status == "needs review":
                ex["status"] = "needs review"
                ex["needs_review"] = True

    night_start = int(c.get("night_start_hour", 22))
    night_end = int(c.get("night_end_hour", 6))

    # Per-track Rules A, B, C, E
    running_candidates: list[dict[str, Any]] = []
    for tr in tracks:
        tid = str(tr["track_id"])
        tp = str(tr.get("type", "")).lower()
        dur = float(tr.get("duration", 0.0))
        if dur < 1.0:
            continue
        loc = str(tr.get("location", "unknown"))
        loc_l = loc.lower()
        st = tr.get("start_time")
        vis = int(tr.get("visits", 1))
        fids = list(tr.get("frame_ids") or ([tr["best_frame"]] if tr.get("best_frame") else []))
        cur_sps, peak_sps, ecs, sps_terms, ecs_terms = _track_scores(tr)

        if tp == "person":
            # Rule A: person at night for >= 3 s
            if _is_night(st, night_start, night_end) and dur >= float(rcfg.get("A_night_person_min_seconds", 3.0)):
                _record_alert(
                    rule="A",
                    obj_key=tid,
                    track_ids=[tid],
                    obj_label="person",
                    colour=str(tr.get("colour", "unclear")),
                    first_seen=str(tr.get("first_seen", "00:00.0")),
                    last_seen=str(tr.get("last_seen", "00:00.0")),
                    frame_ids=fids,
                    snapshot=tr.get("best_frame_url"),
                    cur_sps=cur_sps,
                    peak_sps=peak_sps,
                    ecs=ecs,
                    sps_terms=sps_terms,
                    ecs_terms=ecs_terms,
                    reason=f"Person #{tid} present at night ({st}) for {dur:.1f}s (>= 3s).",
                    recommended_action="Verify nighttime person access and inspect best frame.",
                )

            # Rule B: person at gate or restricted location for >= 20 s
            if ("gate" in loc_l or "restricted" in loc_l) and dur >= float(rcfg.get("B_gate_person_min_seconds", 20.0)):
                _record_alert(
                    rule="B",
                    obj_key=tid,
                    track_ids=[tid],
                    obj_label="person",
                    colour=str(tr.get("colour", "unclear")),
                    first_seen=str(tr.get("first_seen", "00:00.0")),
                    last_seen=str(tr.get("last_seen", "00:00.0")),
                    frame_ids=fids,
                    snapshot=tr.get("best_frame_url"),
                    cur_sps=cur_sps,
                    peak_sps=peak_sps,
                    ecs=ecs,
                    sps_terms=sps_terms,
                    ecs_terms=ecs_terms,
                    reason=f"Person #{tid} at {loc} for {dur:.1f}s (>= 20s).",
                    recommended_action="Check gate authorization and dispatch security review.",
                )

            # Rule C: person near a vehicle for >= 20 s
            near_veh = any(any(vt in nb.lower() for vt in VEHICLE_TYPES) for nb in (tr.get("nearby") or []))
            if near_veh and dur >= float(rcfg.get("C_near_vehicle_min_seconds", 20.0)):
                _record_alert(
                    rule="C",
                    obj_key=tid,
                    track_ids=[tid],
                    obj_label="person",
                    colour=str(tr.get("colour", "unclear")),
                    first_seen=str(tr.get("first_seen", "00:00.0")),
                    last_seen=str(tr.get("last_seen", "00:00.0")),
                    frame_ids=fids,
                    snapshot=tr.get("best_frame_url"),
                    cur_sps=cur_sps,
                    peak_sps=peak_sps,
                    ecs=ecs,
                    sps_terms=sps_terms,
                    ecs_terms=ecs_terms,
                    reason=f"Person #{tid} remained near a vehicle for {dur:.1f}s (>= 20s).",
                    recommended_action="Inspect proximity frames near the vehicle.",
                )

            # Rule D candidate: running
            spd_run = tr.get("movement") == "running"
            vlm_run = "running" in str(tr.get("vlm_activity", "")).lower() or "running" in str(tr.get("activity", "")).lower()
            if (spd_run or vlm_run) and dur >= float(rcfg.get("D_running_together_min_seconds", 2.0)):
                running_candidates.append(
                    {
                        "tr": tr,
                        "disagrees": (spd_run != vlm_run),
                        "scores": (cur_sps, peak_sps, ecs, sps_terms, ecs_terms),
                    }
                )

        # Rule E: same vehicle visits >= 3 times
        if tp in VEHICLE_TYPES and vis >= int(rcfg.get("E_vehicle_repeat_min_visits", 3)):
            _record_alert(
                rule="E",
                obj_key=tid,
                track_ids=[tid],
                obj_label=tp,
                colour=str(tr.get("colour", "unclear")),
                first_seen=str(tr.get("first_seen", "00:00.0")),
                last_seen=str(tr.get("last_seen", "00:00.0")),
                frame_ids=fids,
                snapshot=tr.get("best_frame_url"),
                cur_sps=cur_sps,
                peak_sps=peak_sps,
                ecs=ecs,
                sps_terms=sps_terms,
                ecs_terms=ecs_terms,
                reason=f"{tp.capitalize()} #{tid} visited {vis} times (>= 3).",
                recommended_action="Check vehicle entry log and authorization.",
            )

    # Rule D group: 2+ nearby people running together in the same time window for >= 2 s
    def _mmss_to_s(val: Any, fallback: float = 0.0) -> float:
        try:
            parts = str(val).strip().split(":")
            if len(parts) == 2:
                return int(parts[0]) * 60 + float(parts[1])
        except Exception:
            pass
        return fallback

    def _s_to_mmss(sec: float) -> str:
        sec = max(0.0, float(sec))
        m = int(sec // 60)
        s = sec - m * 60
        return f"{m:02d}:{s:04.1f}"

    d_min_people = int(rcfg.get("D_running_together_min_people", 2))
    d_min_sec = float(rcfg.get("D_running_together_min_seconds", 2.0))
    if len(running_candidates) >= d_min_people:
        n_cand = len(running_candidates)
        adj: list[list[int]] = [[] for _ in range(n_cand)]
        for i in range(n_cand):
            tr_i = running_candidates[i]["tr"]
            tid_i = str(tr_i["track_id"])
            s_i = float(tr_i.get("first_seen_seconds", _mmss_to_s(tr_i.get("first_seen"), 0.0)))
            e_i = float(tr_i.get("last_seen_seconds", _mmss_to_s(tr_i.get("last_seen"), float(tr_i.get("duration", 0.0)))))
            nb_ids_i = set(str(x) for x in (tr_i.get("nearby_track_ids") or []))
            has_nb_field_i = "nearby_track_ids" in tr_i
            for j in range(i + 1, n_cand):
                tr_j = running_candidates[j]["tr"]
                tid_j = str(tr_j["track_id"])
                s_j = float(tr_j.get("first_seen_seconds", _mmss_to_s(tr_j.get("first_seen"), 0.0)))
                e_j = float(tr_j.get("last_seen_seconds", _mmss_to_s(tr_j.get("last_seen"), float(tr_j.get("duration", 0.0)))))
                nb_ids_j = set(str(x) for x in (tr_j.get("nearby_track_ids") or []))
                has_nb_field_j = "nearby_track_ids" in tr_j

                overlap_s = min(e_i, e_j) - max(s_i, s_j)
                if overlap_s < min(1.0, d_min_sec):
                    continue
                if has_nb_field_i or has_nb_field_j:
                    if not (tid_j in nb_ids_i or tid_i in nb_ids_j):
                        continue
                adj[i].append(j)
                adj[j].append(i)

        visited = [False] * n_cand
        for i in range(n_cand):
            if visited[i]:
                continue
            comp_idx: list[int] = []
            stack = [i]
            visited[i] = True
            while stack:
                cur = stack.pop()
                comp_idx.append(cur)
                for nxt in adj[cur]:
                    if not visited[nxt]:
                        visited[nxt] = True
                        stack.append(nxt)
            if len(comp_idx) < d_min_people:
                continue
            comp = [running_candidates[k] for k in comp_idx]
            grp_ids = sorted(str(item["tr"]["track_id"]) for item in comp)
            grp_key = "+".join(grp_ids)
            highest_sps = max(item["scores"][1] for item in comp)
            highest_cur_sps = max(item["scores"][0] for item in comp)
            lowest_ecs = min(item["scores"][2] for item in comp)
            best_sps_item = max(comp, key=lambda x: x["scores"][1])
            low_ecs_item = min(comp, key=lambda x: x["scores"][2])
            any_disagree = any(item["disagrees"] for item in comp)
            all_fids = [
                fid
                for item in comp
                for fid in (item["tr"].get("frame_ids") or [])
            ]
            win_start = max(
                float(item["tr"].get("first_seen_seconds", _mmss_to_s(item["tr"].get("first_seen"), 0.0)))
                for item in comp
            )
            win_end = min(
                float(item["tr"].get("last_seen_seconds", _mmss_to_s(item["tr"].get("last_seen"), float(item["tr"].get("duration", 0.0)))))
                for item in comp
            )
            if win_end <= win_start:
                win_start = min(
                    float(item["tr"].get("first_seen_seconds", _mmss_to_s(item["tr"].get("first_seen"), 0.0)))
                    for item in comp
                )
                win_end = max(
                    float(item["tr"].get("last_seen_seconds", _mmss_to_s(item["tr"].get("last_seen"), float(item["tr"].get("duration", 0.0)))))
                    for item in comp
                )
            _record_alert(
                rule="D",
                obj_key=grp_key,
                track_ids=grp_ids,
                obj_label="person (group)",
                colour=", ".join(str(item["tr"].get("colour", "unclear")) for item in comp),
                first_seen=_s_to_mmss(win_start),
                last_seen=_s_to_mmss(win_end),
                frame_ids=all_fids,
                snapshot=best_sps_item["tr"].get("best_frame_url"),
                cur_sps=highest_cur_sps,
                peak_sps=highest_sps,
                ecs=lowest_ecs,
                sps_terms=best_sps_item["scores"][3],
                ecs_terms=low_ecs_item["scores"][4],
                reason=f"{len(grp_ids)} nearby people (#{', #'.join(grp_ids)}) running together.",
                recommended_action="Dispatch immediate review of running group frames.",
                force_review=any_disagree,
            )

    sorted_alerts = sorted(
        alerts_by_key.values(),
        key=lambda a: (SEVERITY_ORDER.get(a["severity"], 9), -a["peak_sps"]),
    )

    # Build per-rule evaluations (passed | failed | not checked) & Alert Decision Report
    people_tracks = [t for t in tracks if str(t.get("type", "")).lower() == "person"]
    veh_tracks = [t for t in tracks if str(t.get("type", "")).lower() in VEHICLE_TYPES]
    any_time_known = any(
        t.get("start_time") and str(t.get("start_time")).strip().lower() != "unknown"
        for t in tracks
    )
    any_loc_known = any(
        t.get("location") and str(t.get("location")).strip().lower() != "unknown"
        for t in tracks
    )

    rule_evaluations: list[dict[str, Any]] = []
    fired_by_rule = {a["rule"]: a for a in sorted_alerts}

    # Rule A: person at night >= 3s
    a_req = float(rcfg.get("A_night_person_min_seconds", 3.0))
    if "A" in fired_by_rule:
        al = fired_by_rule["A"]
        rule_evaluations.append({
            "rule": "A", "status": "passed", "required_value": f">= {a_req:.0f} s at night",
            "actual_value": al["reason"], "object_id": f"#{','.join(al['track_ids'])}",
            "time": al["time_range"], "sps": al["peak_sps"], "ecs": al["ecs"],
        })
    elif not any_time_known and tracks:
        rule_evaluations.append({
            "rule": "A", "status": "not checked", "required_value": f">= {a_req:.0f} s at night (22:00-06:00)",
            "actual_value": "time is unknown", "object_id": "none", "time": "unknown", "sps": "-", "ecs": "-",
        })
    else:
        best_p = max(people_tracks, key=lambda t: float(t.get("duration", 0.0)), default=None)
        dur_v = float(best_p.get("duration", 0.0)) if best_p else 0.0
        ps, _, pe, _, _ = _track_scores(best_p) if best_p else (0.0, 0.0, 0.0, {}, {})
        rule_evaluations.append({
            "rule": "A", "status": "not met", "required_value": f">= {a_req:.0f} s at night (22:00-06:00)",
            "actual_value": f"Longest person at night was {dur_v:.1f} s" if best_p and _is_night(best_p.get("start_time"), night_start, night_end) else "No person during night hours",
            "object_id": f"#{best_p['track_id']}" if best_p else "none",
            "time": f"{best_p.get('first_seen')}->{best_p.get('last_seen')}" if best_p else "none",
            "sps": round(ps, 3), "ecs": round(pe, 3),
        })

    # Rule B: person at gate or restricted >= 20s
    b_req = float(rcfg.get("B_gate_person_min_seconds", 20.0))
    if "B" in fired_by_rule:
        al = fired_by_rule["B"]
        rule_evaluations.append({
            "rule": "B", "status": "passed", "required_value": f">= {b_req:.0f} s at gate/restricted",
            "actual_value": al["reason"], "object_id": f"#{','.join(al['track_ids'])}",
            "time": al["time_range"], "sps": al["peak_sps"], "ecs": al["ecs"],
        })
    elif not any_loc_known and tracks:
        rule_evaluations.append({
            "rule": "B", "status": "not checked", "required_value": f">= {b_req:.0f} s at gate/restricted",
            "actual_value": "location is unknown", "object_id": "none", "time": "unknown", "sps": "-", "ecs": "-",
        })
    else:
        gate_p = [
            t for t in people_tracks
            if "gate" in str(t.get("location", "")).lower() or "restricted" in str(t.get("location", "")).lower()
        ]
        best_gp = max(gate_p, key=lambda t: float(t.get("duration", 0.0)), default=None)
        dur_v = float(best_gp.get("duration", 0.0)) if best_gp else 0.0
        ps, _, pe, _, _ = _track_scores(best_gp) if best_gp else (0.0, 0.0, 0.0, {}, {})
        rule_evaluations.append({
            "rule": "B", "status": "not met", "required_value": f">= {b_req:.0f} s at gate/restricted",
            "actual_value": f"Longest person at gate/restricted was {dur_v:.1f} s" if best_gp else "No person at gate/restricted location",
            "object_id": f"#{best_gp['track_id']}" if best_gp else "none",
            "time": f"{best_gp.get('first_seen')}->{best_gp.get('last_seen')}" if best_gp else "none",
            "sps": round(ps, 3), "ecs": round(pe, 3),
        })

    # Rule C: person near vehicle >= 20s
    c_req = float(rcfg.get("C_near_vehicle_min_seconds", 20.0))
    if "C" in fired_by_rule:
        al = fired_by_rule["C"]
        rule_evaluations.append({
            "rule": "C", "status": "passed", "required_value": f">= {c_req:.0f} s near vehicle",
            "actual_value": al["reason"], "object_id": f"#{','.join(al['track_ids'])}",
            "time": al["time_range"], "sps": al["peak_sps"], "ecs": al["ecs"],
        })
    else:
        near_p = [
            t for t in people_tracks
            if any(any(vt in nb.lower() for vt in VEHICLE_TYPES) for nb in (t.get("nearby") or []))
        ]
        best_np = max(near_p, key=lambda t: float(t.get("duration", 0.0)), default=None)
        dur_v = float(best_np.get("duration", 0.0)) if best_np else 0.0
        ps, _, pe, _, _ = _track_scores(best_np) if best_np else (0.0, 0.0, 0.0, {}, {})
        rule_evaluations.append({
            "rule": "C", "status": "not met", "required_value": f">= {c_req:.0f} s near vehicle",
            "actual_value": f"Longest time near a vehicle was {dur_v:.1f} s (needs {c_req:.0f} s)" if best_np else "No person observed near a vehicle",
            "object_id": f"#{best_np['track_id']}" if best_np else "none",
            "time": f"{best_np.get('first_seen')}->{best_np.get('last_seen')}" if best_np else "none",
            "sps": round(ps, 3), "ecs": round(pe, 3),
        })

    # Rule D: 2+ nearby people running together >= 2s
    d_req_p = int(rcfg.get("D_running_together_min_people", 2))
    d_req_s = float(rcfg.get("D_running_together_min_seconds", 2.0))
    if "D" in fired_by_rule:
        al = fired_by_rule["D"]
        rule_evaluations.append({
            "rule": "D", "status": "passed", "required_value": f">= {d_req_p} people running >= {d_req_s:.0f} s",
            "actual_value": al["reason"], "object_id": f"#{','.join(al['track_ids'])}",
            "time": al["time_range"], "sps": al["peak_sps"], "ecs": al["ecs"],
        })
    else:
        rule_evaluations.append({
            "rule": "D", "status": "not met", "required_value": f">= {d_req_p} people running >= {d_req_s:.0f} s",
            "actual_value": f"Found {len(running_candidates)} running person track(s) (needs {d_req_p})",
            "object_id": ",".join(f"#{x['tr']['track_id']}" for x in running_candidates) or "none",
            "time": "none", "sps": 0.0, "ecs": 0.0,
        })

    # Rule E: same vehicle visits >= 3
    e_req = int(rcfg.get("E_vehicle_repeat_min_visits", 3))
    if "E" in fired_by_rule:
        al = fired_by_rule["E"]
        rule_evaluations.append({
            "rule": "E", "status": "passed", "required_value": f">= {e_req} visits",
            "actual_value": al["reason"], "object_id": f"#{','.join(al['track_ids'])}",
            "time": al["time_range"], "sps": al["peak_sps"], "ecs": al["ecs"],
        })
    else:
        best_v = max(veh_tracks, key=lambda t: int(t.get("visits", 1)), default=None)
        vis_v = int(best_v.get("visits", 0)) if best_v else 0
        ps, _, pe, _, _ = _track_scores(best_v) if best_v else (0.0, 0.0, 0.0, {}, {})
        rule_evaluations.append({
            "rule": "E", "status": "not met", "required_value": f">= {e_req} visits",
            "actual_value": f"Highest vehicle visits was {vis_v} (needs {e_req})" if best_v else "No vehicle tracks observed",
            "object_id": f"#{best_v['track_id']}" if best_v else "none",
            "time": f"{best_v.get('first_seen')}->{best_v.get('last_seen')}" if best_v else "none",
            "sps": round(ps, 3), "ecs": round(pe, 3),
        })

    if sorted_alerts:
        sentences = [
            f"Alert because {al['reason']} SPS {al['peak_sps']:.2f}, ECS {al['ecs']:.2f}."
            for al in sorted_alerts
        ]
        decision_report = {
            "headline": "Alert raised",
            "sentences": sentences,
            "closest_misses": [],
            "not_checked": [e["actual_value"] for e in rule_evaluations if e["status"] == "not checked"],
            "weak_evidence": [
                f"Rule {w['rule']} (#{w['object_key']}) suppressed: ECS {w['ecs']:.2f} < {ecs_weak_max:.2f} (weak evidence)."
                for w in weak_evidence_logs
            ],
            "rule_evaluations": rule_evaluations,
        }
    else:
        misses = [
            f"Rule {e['rule']}: {e['actual_value']}."
            for e in rule_evaluations
            if e["status"] == "not met"
        ]
        not_chk = [
            f"Rule {e['rule']}: not checked ({e['actual_value']})."
            for e in rule_evaluations
            if e["status"] == "not checked"
        ]
        weak_msgs = [
            f"Rule {w['rule']} (#{w['object_key']}) suppressed: ECS {w['ecs']:.2f} < {ecs_weak_max:.2f} (weak evidence)."
            for w in weak_evidence_logs
        ]
        decision_report = {
            "headline": "No alert raised",
            "sentences": ["No alert raised."] + weak_msgs + misses + not_chk,
            "closest_misses": misses,
            "not_checked": not_chk,
            "weak_evidence": weak_msgs,
            "rule_evaluations": rule_evaluations,
        }

    return {
        "alerts": sorted_alerts,
        "weak_evidence_logs": weak_evidence_logs,
        "decision_report": decision_report,
    }
