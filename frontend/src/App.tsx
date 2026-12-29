import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Eye,
  MessageSquare,
  Play,
  Radio,
  Shield,
  Upload,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "./api";
import type {
  AlertDetail,
  AlertSummary,
  ChatResponse,
  DatasetMode,
  LiveStreamMessage,
  ObservationRow,
  OverviewData,
  RunProgress,
  VideoFrame,
} from "./types";

const STAGE_ORDER = ["ingest", "frames", "detection", "description", "memory", "scoring", "alert"];

export default function App() {
  const [dataset, setDataset] = useState<DatasetMode>("real");
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [frames, setFrames] = useState<VideoFrame[]>([]);
  const [observations, setObservations] = useState<ObservationRow[]>([]);
  const [alerts, setAlerts] = useState<AlertSummary[]>([]);
  const [selectedAlert, setSelectedAlert] = useState<AlertDetail | null>(null);
  const [selectedFrameId, setSelectedFrameId] = useState<string | null>(null);
  const [searchQ, setSearchQ] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Live replay / upload controls
  const [samples, setSamples] = useState<Array<{ name: string; size_bytes: number }>>([]);
  const [chosenSample, setChosenSample] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [zone, setZone] = useState("parking");
  const [samplingInterval, setSamplingInterval] = useState(1.0); // 1 FPS default (1-2 FPS)
  const [liveDelay, setLiveDelay] = useState(0.5);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [runProgress, setRunProgress] = useState<RunProgress | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [liveFrames, setLiveFrames] = useState<LiveStreamMessage[]>([]);
  const [vlmNotes, setVlmNotes] = useState<Record<string, LiveStreamMessage["vlm"]>>({});

  // Operator escalation note
  const [opNote, setOpNote] = useState("");
  // Ask Sentinel drawer
  const [chatOpen, setChatOpen] = useState(false);
  const [chatInput, setChatInput] = useState("");
  const [chatLog, setChatLog] = useState<ChatResponse[]>([]);

  const videoRef = useRef<HTMLVideoElement | null>(null);

  const loadSnapshot = async (ds: DatasetMode, runId: string | null = null) => {
    setLoading(true);
    setError(null);
    try {
      const [ov, fr, ob, al, sm] = await Promise.all([
        api.overview(ds),
        api.frames(ds, runId),
        api.observations(ds, runId),
        api.alerts(ds),
        api.samples(),
      ]);
      setOverview(ov);
      setFrames(fr);
      setObservations(ob);
      setAlerts(al);
      setSamples(sm);
      if (sm.length && !chosenSample) setChosenSample(sm[0].name);
      if (fr.length) setSelectedFrameId((prev) => prev || fr[0].frame_id);
      if (al.length) {
        setSelectedAlert(await api.alertDetail(al[0].alert_id, ds));
      } else {
        setSelectedAlert(null);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load Sentinel data.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    setSelectedFrameId(null);
    loadSnapshot(dataset, activeRunId);
  }, [dataset]);

  // Connect WebSocket when a live run starts
  useEffect(() => {
    if (!activeRunId) return;
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${window.location.host}/api/ws/runs/${activeRunId}`);
    setWsConnected(true);
    ws.onmessage = async (evt) => {
      const msg: LiveStreamMessage = JSON.parse(evt.data);
      if (msg.type === "frame") {
        setLiveFrames((prev) => [...prev, msg]);
        if (msg.frame_id) setSelectedFrameId(msg.frame_id);
      } else if (msg.type === "vlm_update" && msg.frame_id && msg.vlm) {
        setVlmNotes((prev) => ({ ...prev, [msg.frame_id!]: msg.vlm }));
      } else if (msg.type === "completed" || msg.type === "state" || msg.type === "error") {
        if (msg.error) setError(msg.error);
        await loadSnapshot(dataset, activeRunId);
        setRunProgress(await api.runProgress(activeRunId));
      }
    };
    ws.onclose = () => setWsConnected(false);
    ws.onerror = () => setWsConnected(false);
    return () => ws.close();
  }, [activeRunId]);

  const handleStartLiveReplay = async () => {
    setError(null);
    setLiveFrames([]);
    setVlmNotes({});
    try {
      let sourceKind: "sample" | "uploaded" = "sample";
      let sourceName = chosenSample;
      if (uploadFile) {
        const up = await api.uploadVideo(uploadFile, JSON.stringify({ simulated: true, zone }));
        sourceKind = "uploaded";
        sourceName = up.upload_name;
      }
      const res = await api.startRun(
        {
          source_kind: sourceKind,
          source_name: sourceName,
          zone,
          sampling_interval_seconds: samplingInterval,
          max_frames: 30,
          enable_tracking: true,
          live_replay_delay_seconds: liveDelay,
        },
        "real"
      );
      setDataset("real");
      setActiveRunId(res.run_id);
      setRunProgress(await api.runProgress(res.run_id));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start live replay.");
    }
  };

  const handleOperatorAction = async (action: "acknowledged" | "escalated" | "dismissed") => {
    if (!selectedAlert) return;
    try {
      await api.alertAction(selectedAlert.alert_id, action, opNote, dataset);
      setOpNote("");
      setSelectedAlert(await api.alertDetail(selectedAlert.alert_id, dataset));
      setAlerts(await api.alerts(dataset));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to record operator action.");
    }
  };

  const handleAsk = async () => {
    if (!chatInput.trim()) return;
    try {
      const res = await api.chat(chatInput.trim(), dataset);
      setChatLog((prev) => [...prev, res]);
      setChatInput("");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Chat failed.");
    }
  };

  const jumpToFrame = (fid: string) => {
    setSelectedFrameId(fid);
    const target = frames.find((f) => f.frame_id === fid);
    if (videoRef.current && target?.source_timestamp_ms != null) {
      videoRef.current.currentTime = target.source_timestamp_ms / 1000;
    }
  };

  const activeLive = liveFrames.find((m) => m.frame_id === selectedFrameId) || liveFrames[liveFrames.length - 1];
  const selectedFrame = frames.find((f) => f.frame_id === selectedFrameId) || frames[0] || null;
  const filteredObs = observations.filter((o) => {
    if (!searchQ.trim()) return true;
    const q = searchQ.toLowerCase();
    return (
      o.frame_id.toLowerCase().includes(q) ||
      o.activity.toLowerCase().includes(q) ||
      (o.description || "").toLowerCase().includes(q) ||
      (o.object_category || "").toLowerCase().includes(q)
    );
  });

  // Charts derived strictly from current observations & frames (no mock data)
  const spsOverTime = observations.map((o, i) => ({
    idx: i + 1,
    frame: o.frame_id.slice(-6),
    sps: o.sps != null ? Number((o.sps / 100).toFixed(2)) : 0,
  }));
  const zoneCounts = Object.entries(
    observations.reduce<Record<string, number>>((acc, o) => {
      acc[o.zone] = (acc[o.zone] || 0) + 1;
      return acc;
    }, {})
  ).map(([zoneName, count]) => ({ zone: zoneName, count }));

  const obsCount = activeRunId ? liveFrames.length || observations.length : observations.length;

  return (
    <div className="min-h-screen bg-soc-bg text-slate-100 flex flex-col">
      {/* Top SOC Control Bar */}
      <header className="border-b border-soc-border bg-soc-sidebar px-4 py-2.5 flex flex-wrap items-center gap-3 justify-between">
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-1.5 font-bold text-sky-400">
            <Shield size={18} /> SENTINEL LIVE MONITOR
          </div>
          <span className={`text-xs px-2 py-0.5 rounded-full border ${wsConnected ? "border-emerald-500/40 text-emerald-300 bg-emerald-950/50" : "border-slate-700 text-slate-400"}`}>
            <Radio size={11} className="inline mr-1" />
            {wsConnected ? "WS LIVE" : "READY"}
          </span>
          <select
            value={dataset}
            onChange={(e) => {
              setActiveRunId(null);
              setDataset(e.target.value as DatasetMode);
            }}
            className="bg-soc-surface border border-soc-border rounded px-2 py-1 text-xs"
          >
            <option value="real">Real Video Dataset</option>
            <option value="synthetic">Synthetic Regression</option>
          </select>
        </div>

        {/* Simulated Live Replay Controls */}
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <select
            value={chosenSample}
            onChange={(e) => setChosenSample(e.target.value)}
            className="bg-soc-surface border border-soc-border rounded px-2 py-1"
          >
            {samples.map((s) => (
              <option key={s.name} value={s.name}>{s.name}</option>
            ))}
          </select>
          <label className="cursor-pointer px-2 py-1 rounded border border-soc-border bg-soc-surface hover:bg-slate-800 flex items-center gap-1">
            <Upload size={12} /> {uploadFile ? uploadFile.name.slice(0, 18) : "Upload MP4"}
            <input type="file" accept=".mp4,.avi,.mov,.mkv" className="hidden" onChange={(e) => setUploadFile(e.target.files?.[0] || null)} />
          </label>
          <select value={zone} onChange={(e) => setZone(e.target.value)} className="bg-soc-surface border border-soc-border rounded px-2 py-1">
            {["main_gate", "parking", "warehouse", "restricted_gate", "perimeter", "control_room_exterior"].map((z) => (
              <option key={z} value={z}>{z}</option>
            ))}
          </select>
          <select value={samplingInterval} onChange={(e) => setSamplingInterval(Number(e.target.value))} className="bg-soc-surface border border-soc-border rounded px-2 py-1">
            <option value={0.5}>2 FPS (0.5s)</option>
            <option value={1.0}>1 FPS (1.0s)</option>
            <option value={2.0}>0.5 FPS (2.0s)</option>
          </select>
          <button
            onClick={handleStartLiveReplay}
            className="px-3 py-1 rounded bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold flex items-center gap-1"
          >
            <Play size={12} /> Replay Live
          </button>
          <button
            onClick={() => setChatOpen((v) => !v)}
            className="px-2.5 py-1 rounded border border-sky-500/40 text-sky-300 hover:bg-sky-950/50 flex items-center gap-1"
          >
            <MessageSquare size={12} /> Ask Sentinel
          </button>
        </div>
      </header>

      {error && (
        <div className="mx-4 mt-2 rounded border border-red-500/40 bg-red-950/50 px-3 py-1.5 text-xs text-red-200">
          {error}
        </div>
      )}

      {/* Main Two-Column Live Monitor */}
      <div className="grid lg:grid-cols-12 gap-4 p-4">
        {/* LEFT: Video + Annotated Boxes + Track IDs + Zone Overlay + Simulated Telemetry */}
        <section className="lg:col-span-7 space-y-3">
          <div className="rounded border border-soc-border bg-soc-surface p-3 space-y-2">
            <div className="flex items-center justify-between text-xs">
              <span className="font-semibold text-slate-200 flex items-center gap-1.5">
                <Eye size={14} className="text-sky-400" />
                Visual Feed & Detections {selectedFrame ? `· ${selectedFrame.frame_id}` : ""}
              </span>
              <span className="px-2 py-0.5 rounded bg-amber-500/15 border border-amber-500/30 text-amber-300 text-[11px]">
                ZONE: {(activeLive?.observation?.zone || selectedFrame?.zone || zone).toUpperCase()} · SIMULATED TELEMETRY
              </span>
            </div>

            {selectedFrame?.video_id ? (
              <div className="grid md:grid-cols-2 gap-2">
                <div>
                  <div className="text-[11px] text-slate-400 mb-1">Annotated (Boxes + Track IDs)</div>
                  <img
                    src={
                      activeLive?.annotated_url ||
                      `/api/frames/${selectedFrame.frame_id}/image/annotated?dataset=${dataset}`
                    }
                    alt="Annotated frame"
                    className="w-full rounded border border-soc-border"
                  />
                </div>
                <div>
                  <div className="text-[11px] text-slate-400 mb-1">Synced Video Replay</div>
                  <video
                    ref={videoRef}
                    controls
                    src={`/api/videos/${selectedFrame.video_id}/stream?dataset=${dataset}`}
                    className="w-full rounded border border-soc-border"
                  />
                </div>
              </div>
            ) : (
              <div className="rounded border border-dashed border-soc-border p-8 text-center text-xs text-slate-400">
                {loading ? "Loading frames..." : "Synthetic textual mode active — click Replay Live to stream real video frames."}
              </div>
            )}

            {/* Simulated Telemetry + VLM Key-Event Strip */}
            <div className="grid sm:grid-cols-2 gap-2 text-xs pt-1">
              <div className="rounded bg-soc-bg border border-soc-border p-2">
                <div className="text-[10px] uppercase text-slate-400">Simulated Telemetry</div>
                {activeLive?.simulated_telemetry ? (
                  <div className="font-mono text-[11px] mt-0.5 text-slate-200">
                    zone={activeLive.simulated_telemetry.zone} | x={activeLive.simulated_telemetry.x} y={activeLive.simulated_telemetry.y} | alt={activeLive.simulated_telemetry.altitude}m
                  </div>
                ) : (
                  <div className="text-slate-400 mt-0.5">
                    {selectedFrame?.telemetry_status ? `status=${selectedFrame.telemetry_status} (simulated/stored)` : "No telemetry attached"}
                  </div>
                )}
              </div>
              <div className="rounded bg-soc-bg border border-soc-border p-2">
                <div className="text-[10px] uppercase text-slate-400">VLM Key-Event Description</div>
                {selectedFrame && vlmNotes[selectedFrame.frame_id] ? (
                  <div className="text-[11px] mt-0.5 text-sky-200">
                    {vlmNotes[selectedFrame.frame_id]!.one_line_observation} ({vlmNotes[selectedFrame.frame_id]!.source})
                  </div>
                ) : (
                  <div className="text-slate-400 mt-0.5 text-[11px]">
                    Non-blocking VLM runs on key events (set SENTINEL_VLM_API_KEY in .env).
                  </div>
                )}
              </div>
            </div>

            {runProgress && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {STAGE_ORDER.map((st) => {
                  const s = runProgress.stages[st]?.status || "pending";
                  return (
                    <span key={st} className={`text-[10px] px-2 py-0.5 rounded font-mono border ${s === "done" ? "border-emerald-500/40 text-emerald-300" : s === "failed" ? "border-red-500/40 text-red-300" : "border-slate-700 text-slate-400"}`}>
                      {st}: {s}
                    </span>
                  );
                })}
              </div>
            )}
          </div>
        </section>

        {/* RIGHT: Active Alert + "Why?" (SPS/ECS Term by Term) + Operator Escalation */}
        <section className="lg:col-span-5 space-y-3">
          <div className="rounded border border-soc-border bg-soc-surface p-3 space-y-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
                <AlertTriangle size={14} className="text-amber-400" /> Active Alert & Escalation
              </span>
              {alerts.length > 0 && (
                <select
                  value={selectedAlert?.alert_id || ""}
                  onChange={async (e) => setSelectedAlert(await api.alertDetail(e.target.value, dataset))}
                  className="bg-soc-bg border border-soc-border rounded px-2 py-0.5 text-xs"
                >
                  {alerts.map((a) => (
                    <option key={a.alert_id} value={a.alert_id}>
                      {a.alert_id} · {a.severity.toUpperCase()} ({a.status})
                    </option>
                  ))}
                </select>
              )}
            </div>

            {!selectedAlert ? (
              <div className="rounded bg-soc-bg border border-soc-border p-4 text-xs text-slate-300 space-y-1">
                <div className="font-semibold text-emerald-300 flex items-center gap-1">
                  <CheckCircle2 size={14} /> Normal Run — No Alert Raised
                </div>
                <p className="text-slate-400">
                  Existing deterministic rules evaluated {observations.length} observation(s) and raised 0 alerts.
                  All observations remain visible in the log below.
                </p>
              </div>
            ) : (
              <div className="space-y-2.5 text-xs">
                <div className="rounded bg-soc-bg border border-soc-border p-2.5 space-y-1">
                  <div className="font-semibold text-slate-100">{selectedAlert.title}</div>
                  <div>Rule: <code className="text-sky-300">{selectedAlert.rule_id}</code> · Status: <strong className="uppercase text-amber-300">{selectedAlert.status}</strong></div>
                  <div className="text-slate-300">{selectedAlert.rationale}</div>
                  <div className="text-amber-200">Action: {selectedAlert.recommended_action}</div>
                </div>

                {/* Escalation State Flow & Operator Controls */}
                <div className="rounded bg-soc-bg border border-soc-border p-2 space-y-2">
                  <div className="text-[10px] uppercase text-slate-400">
                    Lifecycle: New → Verifying → Alert/Log → {selectedAlert.status.toUpperCase()}
                  </div>
                  <input
                    value={opNote}
                    onChange={(e) => setOpNote(e.target.value)}
                    placeholder="Operator note (optional)..."
                    className="w-full bg-soc-surface border border-soc-border rounded px-2 py-1 text-xs"
                  />
                  <div className="flex gap-1.5">
                    <button onClick={() => handleOperatorAction("acknowledged")} className="px-2.5 py-1 rounded bg-emerald-600/80 hover:bg-emerald-500 text-white text-xs">Acknowledge</button>
                    <button onClick={() => handleOperatorAction("escalated")} className="px-2.5 py-1 rounded bg-red-600/80 hover:bg-red-500 text-white text-xs">Escalate</button>
                    <button onClick={() => handleOperatorAction("dismissed")} className="px-2.5 py-1 rounded bg-slate-700 hover:bg-slate-600 text-white text-xs">Dismiss</button>
                  </div>
                  {selectedAlert.operator_actions?.length > 0 && (
                    <div className="text-[11px] text-slate-400">
                      Last action: {selectedAlert.operator_actions[selectedAlert.operator_actions.length - 1].action_status} at {selectedAlert.operator_actions[selectedAlert.operator_actions.length - 1].acted_at}
                    </div>
                  )}
                </div>

                {/* SPS & ECS Term-by-Term */}
                <div className="grid grid-cols-2 gap-2">
                  <div className="rounded bg-soc-bg border border-soc-border p-2">
                    <div className="font-semibold text-orange-300 mb-1">SPS ({(selectedAlert.sps / 100).toFixed(2)})</div>
                    {selectedAlert.sps_terms.map((t) => (
                      <div key={t.term} className="flex justify-between text-[11px] border-t border-soc-border py-0.5">
                        <span className="truncate pr-1">{t.term.split(" ")[0]}</span>
                        <span className="font-mono">{t.value}×{t.weight}={t.contribution}</span>
                      </div>
                    ))}
                  </div>
                  <div className="rounded bg-soc-bg border border-soc-border p-2">
                    <div className="font-semibold text-sky-300 mb-1">ECS ({(selectedAlert.ecs / 100).toFixed(2)})</div>
                    {selectedAlert.ecs_terms.map((t) => (
                      <div key={t.term} className="flex justify-between text-[11px] border-t border-soc-border py-0.5">
                        <span className="truncate pr-1">{t.term.split(" ")[0]}</span>
                        <span className="font-mono">{t.value}×{t.weight}={t.contribution}</span>
                      </div>
                    ))}
                  </div>
                </div>

                {selectedAlert.verify_result && (
                  <div className="rounded bg-soc-bg border border-soc-border p-2 text-[11px]">
                    <strong>VERIFY:</strong> {selectedAlert.verify_result.rationale}
                  </div>
                )}

                <div className="flex flex-wrap gap-1">
                  {selectedAlert.evidence_frame_ids.map((fid) => (
                    <button key={fid} onClick={() => jumpToFrame(fid)} className="px-2 py-0.5 rounded bg-sky-500/20 text-sky-300 font-mono text-[11px]">
                      {fid}
                    </button>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      {/* BOTTOM: Live Counts, SPS Over Time, Zone Activity, Observation Log */}
      <section className="px-4 pb-6 space-y-3">
        <div className="grid grid-cols-2 md:grid-cols-5 gap-2">
          {[
            ["Frames", frames.length],
            ["Observations", obsCount],
            ["Detections", overview?.video_kpis.detection_instances ?? 0],
            ["Events", overview?.kpis.total_events ?? 0],
            ["Alerts", alerts.length],
          ].map(([k, v]) => (
            <div key={String(k)} className="rounded border border-soc-border bg-soc-surface px-3 py-2">
              <div className="text-[10px] uppercase text-slate-400">{k}</div>
              <div className="text-lg font-bold">{v}</div>
            </div>
          ))}
        </div>

        <div className="grid md:grid-cols-2 gap-3">
          <div className="rounded border border-soc-border bg-soc-surface p-3 h-48">
            <div className="text-xs font-semibold mb-1 flex items-center gap-1"><Activity size={13} /> SPS Over Time (0–1)</div>
            <ResponsiveContainer width="100%" height="85%">
              <LineChart data={spsOverTime}>
                <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                <XAxis dataKey="frame" stroke="#94A3B8" fontSize={10} />
                <YAxis domain={[0, 1]} stroke="#94A3B8" fontSize={10} />
                <Tooltip />
                <Line type="monotone" dataKey="sps" stroke="#F97316" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="rounded border border-soc-border bg-soc-surface p-3 h-48">
            <div className="text-xs font-semibold mb-1">Zone Activity (Observations)</div>
            <ResponsiveContainer width="100%" height="85%">
              <BarChart data={zoneCounts}>
                <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                <XAxis dataKey="zone" stroke="#94A3B8" fontSize={10} />
                <YAxis stroke="#94A3B8" fontSize={10} />
                <Tooltip />
                <Bar dataKey="count" fill="#38BDF8" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Searchable Observation Log & Event Timeline */}
        <div className="rounded border border-soc-border bg-soc-surface p-3 space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-xs font-semibold">Observation Log & Event Timeline (Click row to jump to frame)</span>
            <input
              value={searchQ}
              onChange={(e) => setSearchQ(e.target.value)}
              placeholder="Search frame, category, activity..."
              className="bg-soc-bg border border-soc-border rounded px-2.5 py-1 text-xs w-64"
            />
          </div>
          <div className="max-h-60 overflow-y-auto">
            <table className="w-full text-xs text-left">
              <thead className="bg-slate-900 text-slate-400 sticky top-0">
                <tr>
                  <th className="p-1.5">Frame</th>
                  <th className="p-1.5">Time</th>
                  <th className="p-1.5">Zone</th>
                  <th className="p-1.5">Category</th>
                  <th className="p-1.5">Activity</th>
                  <th className="p-1.5">Event</th>
                  <th className="p-1.5">SPS / ECS</th>
                </tr>
              </thead>
              <tbody>
                {filteredObs.slice(0, 60).map((o) => (
                  <tr
                    key={o.observation_id}
                    onClick={() => jumpToFrame(o.frame_id)}
                    className={`border-t border-soc-border cursor-pointer hover:bg-slate-800/60 ${selectedFrameId === o.frame_id ? "bg-sky-950/40" : ""}`}
                  >
                    <td className="p-1.5 font-mono text-sky-400">{o.frame_id}</td>
                    <td className="p-1.5 font-mono text-[11px]">{o.timestamp.slice(11, 19)}Z</td>
                    <td className="p-1.5">{o.zone}</td>
                    <td className="p-1.5">{o.object_category || "clear"}</td>
                    <td className="p-1.5">{o.activity}</td>
                    <td className="p-1.5 font-mono">{o.event_id || "—"}</td>
                    <td className="p-1.5 font-mono">
                      {o.sps != null ? `${(o.sps / 100).toFixed(2)} / ${((o.ecs || 0) / 100).toFixed(2)}` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            {!filteredObs.length && (
              <div className="p-4 text-center text-xs text-slate-400">No observations match the filter.</div>
            )}
          </div>
        </div>
      </section>

      {/* Ask Sentinel Slide-Over Drawer */}
      {chatOpen && (
        <aside className="fixed right-4 bottom-4 w-96 max-w-[92vw] rounded-lg border border-sky-500/40 bg-soc-sidebar shadow-2xl p-3 space-y-2 z-50">
          <div className="flex justify-between items-center text-xs font-semibold text-sky-300">
            <span>Ask Sentinel (Read-Only)</span>
            <button onClick={() => setChatOpen(false)} className="text-slate-400 hover:text-white">✕</button>
          </div>
          <div className="max-h-56 overflow-y-auto space-y-2 text-xs">
            {chatLog.map((c, i) => (
              <div key={i} className="rounded bg-soc-surface border border-soc-border p-2 space-y-1">
                <div className="text-slate-400">Q: {c.question}</div>
                <div>{c.answer}</div>
                {c.cited_frame_ids.length > 0 && (
                  <div className="flex flex-wrap gap-1">
                    {c.cited_frame_ids.map((fid) => (
                      <button key={fid} onClick={() => jumpToFrame(fid)} className="px-1.5 py-0.5 rounded bg-sky-500/20 text-sky-300 font-mono text-[10px]">
                        {fid}
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>
          <div className="flex gap-1.5">
            <input
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && handleAsk()}
              placeholder="Ask about detections, alerts, truck..."
              className="flex-1 bg-soc-surface border border-soc-border rounded px-2 py-1 text-xs"
            />
            <button onClick={handleAsk} className="px-3 py-1 rounded bg-sky-500 text-slate-950 font-semibold text-xs">Ask</button>
          </div>
        </aside>
      )}
    </div>
  );
}
