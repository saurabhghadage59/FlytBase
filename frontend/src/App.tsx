import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Bike,
  Car,
  ChevronLeft,
  ChevronRight,
  Eye,
  MessageSquare,
  Pause,
  Play,
  Radio,
  Shield,
  Upload,
  User,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  Pie,
  PieChart,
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
const DONUT_COLORS = ["#38BDF8", "#F97316", "#22C55E", "#F59E0B", "#A855F7"];

const RULE_LABELS: Record<string, string> = {
  RULE_A_HIGH_SPS_RESTRICTED_ZONE: "High Pressure in Restricted Zone",
  RULE_B_REPEATED_RESTRICTED_HOURS: "Repeat Visit (Restricted Hours)",
  RULE_C_ELEVATED_SPS_STRONG_EVIDENCE: "Elevated Pressure + Strong Evidence",
  RULE_D_HIGH_SPS_LOW_ECS_REVIEW: "High Pressure / Low Evidence (Review)",
  RULE_E_INCOMPLETE_EVIDENCE_LIMITATION: "Evidence Limitation Recorded",
  RULE_F_RESTRICTED_LOITERING_WANDERING: "Loitering / Wandering Near Gate",
  RULE_G_RESTRICTED_ZONE_ENTRY: "Restricted Zone Entry",
};

const humanRule = (id: string) => RULE_LABELS[id] || id;

export default function App() {
  const [dataset, setDataset] = useState<DatasetMode>("real");
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [frames, setFrames] = useState<VideoFrame[]>([]);
  const [observations, setObservations] = useState<ObservationRow[]>([]);
  const [alerts, setAlerts] = useState<AlertSummary[]>([]);
  const [selectedAlert, setSelectedAlert] = useState<AlertDetail | null>(null);
  const [selectedFrameId, setSelectedFrameId] = useState<string | null>(null);
  const [searchQ, setSearchQ] = useState("");
  const [error, setError] = useState<string | null>(null);

  // Live replay / upload controls
  const [samples, setSamples] = useState<Array<{ name: string; size_bytes: number }>>([]);
  const [chosenSample, setChosenSample] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [zone, setZone] = useState("parking");
  const [samplingInterval, setSamplingInterval] = useState(1.0);
  const [activeRunId, setActiveRunId] = useState<string | null>(null);
  const [runProgress, setRunProgress] = useState<RunProgress | null>(null);
  const [wsConnected, setWsConnected] = useState(false);
  const [liveFrames, setLiveFrames] = useState<LiveStreamMessage[]>([]);
  const [vlmNotes, setVlmNotes] = useState<Record<string, LiveStreamMessage["vlm"]>>({});

  // Video & overlay playback
  const [isPlaying, setIsPlaying] = useState(false);
  const [mainTab, setMainTab] = useState<"monitor" | "alerts">("monitor");
  const [bottomTab, setBottomTab] = useState<"insights" | "log">("insights");
  const [opNote, setOpNote] = useState("");
  const [chatOpen, setChatOpen] = useState(false);
  const [chatInput, setChatInput] = useState("");
  const [chatLog, setChatLog] = useState<ChatResponse[]>([]);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const heatmapRef = useRef<HTMLCanvasElement | null>(null);

  const loadSnapshot = async (ds: DatasetMode, runId: string | null = null) => {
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
    }
  };

  useEffect(() => {
    setSelectedFrameId(null);
    loadSnapshot(dataset, activeRunId);
  }, [dataset]);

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

  const selectedIndex = Math.max(
    0,
    frames.findIndex((f) => f.frame_id === selectedFrameId)
  );
  const selectedFrame = frames[selectedIndex] || null;
  const activeLive = liveFrames.find((m) => m.frame_id === selectedFrame?.frame_id);

  // Draw real detection-center trajectory heatmap on canvas (zero fabricated points)
  useEffect(() => {
    const canvas = heatmapRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#060B16";
    ctx.fillRect(0, 0, w, h);

    // Subtle tactical grid
    ctx.strokeStyle = "rgba(56, 189, 248, 0.08)";
    ctx.lineWidth = 1;
    for (let gx = 0; gx < w; gx += 32) {
      ctx.beginPath();
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, h);
      ctx.stroke();
    }
    for (let gy = 0; gy < h; gy += 24) {
      ctx.beginPath();
      ctx.moveTo(0, gy);
      ctx.lineTo(w, gy);
      ctx.stroke();
    }

    const pts: Array<{ cx: number; cy: number; cls: string }> = [];
    for (const f of frames) {
      for (const d of f.detections || []) {
        const cx = ((d.x_min + d.x_max) / 2 / 768) * w;
        const cy = ((d.y_min + d.y_max) / 2 / 432) * h;
        pts.push({ cx, cy, cls: d.class_name });
      }
    }
    if (!pts.length) {
      ctx.fillStyle = "#64748B";
      ctx.font = "11px Inter, sans-serif";
      ctx.fillText("No spatial bounding-box detections in active dataset", 16, h / 2);
      return;
    }

    // Draw radial heat blobs for actual detection centers
    for (const p of pts) {
      const grad = ctx.createRadialGradient(p.cx, p.cy, 2, p.cx, p.cy, 26);
      grad.addColorStop(0, p.cls === "person" ? "rgba(34, 197, 94, 0.55)" : "rgba(249, 115, 22, 0.55)");
      grad.addColorStop(0.5, "rgba(245, 158, 11, 0.18)");
      grad.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(p.cx, p.cy, 26, 0, Math.PI * 2);
      ctx.fill();
    }
  }, [frames]);

  const handleStartLiveReplay = async () => {
    setError(null);
    setLiveFrames([]);
    setVlmNotes({});
    setFrames([]);
    setObservations([]);
    setAlerts([]);
    setSelectedAlert(null);
    setSelectedFrameId(null);
    setOverview(null);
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
          live_replay_delay_seconds: 0.4,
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
      setError(e instanceof Error ? e.message : "Failed to save operator action.");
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

  const jumpToIndex = (idx: number) => {
    if (!frames.length) return;
    const clamped = Math.max(0, Math.min(frames.length - 1, idx));
    const target = frames[clamped];
    setSelectedFrameId(target.frame_id);
    if (videoRef.current && target.source_timestamp_ms != null) {
      videoRef.current.currentTime = target.source_timestamp_ms / 1000;
    }
  };

  const jumpToFrame = (fid: string) => {
    const idx = frames.findIndex((f) => f.frame_id === fid);
    if (idx >= 0) jumpToIndex(idx);
  };

  const togglePlay = () => {
    if (!videoRef.current) return;
    if (videoRef.current.paused) {
      videoRef.current.play();
      setIsPlaying(true);
    } else {
      videoRef.current.pause();
      setIsPlaying(false);
    }
  };

  // Real derived analytics (zero mock values)
  const classCounts = overview?.video_kpis.class_counts || {};
  const totalDets = Object.values(classCounts).reduce((a, b) => a + b, 0);
  const donutData = Object.entries(classCounts).map(([name, value]) => ({
    name: name.charAt(0).toUpperCase() + name.slice(1),
    value,
    pct: totalDets ? Math.round((value / totalDets) * 100) : 0,
  }));

  const spsChartData = useMemo(
    () =>
      observations.slice(0, 35).map((o, i) => ({
        idx: `#${i + 1}`,
        sps: o.sps != null ? Number((o.sps / 100).toFixed(2)) : 0,
        ecs: o.ecs != null ? Number((o.ecs / 100).toFixed(2)) : 0,
      })),
    [observations]
  );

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

  const curSec = ((selectedFrame?.source_timestamp_ms || 0) / 1000).toFixed(1);
  const totalSec = frames.length
    ? (((frames[frames.length - 1]?.source_timestamp_ms || 0) / 1000).toFixed(1))
    : "0.0";

  return (
    <div className="min-h-screen bg-[#050912] text-slate-100 flex flex-col text-xs">
      {/* Slim Tactical Header Bar */}
      <header className="border-b border-slate-800/80 bg-[#080E1C] px-4 py-2 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-3">
          <span className="flex items-center gap-1.5 font-bold text-sm tracking-wide text-sky-400">
            <Shield size={16} /> SENTINEL TACTICAL SOC
          </span>
          <span className={`px-2 py-0.5 rounded-full text-[10px] border ${wsConnected ? "border-emerald-500/40 bg-emerald-950/60 text-emerald-300" : "border-slate-700 text-slate-400"}`}>
            <Radio size={10} className="inline mr-1" />
            {wsConnected ? "LIVE STREAM" : "STANDBY"}
          </span>
          <span className="px-2 py-0.5 rounded bg-[#0E1729] border border-sky-500/30 text-[11px] text-sky-300 font-mono">
            REAL VIDEO · CUSTOM YOLO11N
          </span>
          <div className="flex items-center gap-1 ml-2 bg-[#060B16] border border-slate-800 rounded p-0.5">
            <button
              onClick={() => setMainTab("monitor")}
              className={`px-2.5 py-1 rounded text-[11px] font-semibold transition ${mainTab === "monitor" ? "bg-sky-500/20 text-sky-300 border border-sky-500/40" : "text-slate-400 hover:text-slate-200"}`}
            >
              Live Monitor
            </button>
            <button
              onClick={() => setMainTab("alerts")}
              className={`px-2.5 py-1 rounded text-[11px] font-semibold flex items-center gap-1 transition ${mainTab === "alerts" ? "bg-amber-500/20 text-amber-300 border border-amber-500/40" : "text-slate-400 hover:text-slate-200"}`}
            >
              <AlertTriangle size={11} /> Alerts & Escalation ({alerts.length})
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
          <select
            value={chosenSample}
            onChange={(e) => setChosenSample(e.target.value)}
            className="bg-[#0E1729] border border-slate-700/80 rounded px-2 py-1 text-[11px]"
          >
            {samples.map((s) => (
              <option key={s.name} value={s.name}>{s.name}</option>
            ))}
          </select>
          <label className="cursor-pointer px-2 py-1 rounded border border-slate-700/80 bg-[#0E1729] hover:bg-slate-800 flex items-center gap-1">
            <Upload size={11} /> {uploadFile ? uploadFile.name.slice(0, 14) : "Upload MP4"}
            <input type="file" accept=".mp4,.avi,.mov,.mkv" className="hidden" onChange={(e) => setUploadFile(e.target.files?.[0] || null)} />
          </label>
          <select value={zone} onChange={(e) => setZone(e.target.value)} className="bg-[#0E1729] border border-slate-700/80 rounded px-2 py-1 text-[11px]">
            {["main_gate", "parking", "warehouse", "restricted_gate", "perimeter", "control_room_exterior"].map((z) => (
              <option key={z} value={z}>{z}</option>
            ))}
          </select>
          <select value={samplingInterval} onChange={(e) => setSamplingInterval(Number(e.target.value))} className="bg-[#0E1729] border border-slate-700/80 rounded px-2 py-1 text-[11px]">
            <option value={0.5}>2 FPS</option>
            <option value={1.0}>1 FPS</option>
            <option value={2.0}>0.5 FPS</option>
          </select>
          <button onClick={handleStartLiveReplay} className="px-3 py-1 rounded bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold flex items-center gap-1">
            <Play size={11} /> Replay Live
          </button>
          <button onClick={() => setChatOpen((v) => !v)} className="px-2.5 py-1 rounded border border-sky-500/40 text-sky-300 hover:bg-sky-950/50 flex items-center gap-1">
            <MessageSquare size={11} /> Ask Sentinel
          </button>
        </div>
      </header>

      {error && (
        <div className="mx-3 mt-2 rounded border border-red-500/40 bg-red-950/60 px-3 py-1.5 text-red-200">
          {error}
        </div>
      )}

      {overview?.summary && (
        <div className="mx-3 mt-2 rounded border border-sky-500/30 bg-[#0A1324] px-3 py-2 flex flex-wrap items-center justify-between gap-2">
          <div className="text-[11px] text-slate-200">
            <strong className="text-sky-400 mr-1.5">AI VIDEO SUMMARY:</strong>
            {overview.summary}
          </div>
          <div className="flex gap-1.5">
            <button onClick={() => { setChatOpen(true); setChatInput("Give summary from 12:00 to 13:00"); }} className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-[10px] text-sky-300">
              Time Summary
            </button>
            <button onClick={() => { setChatOpen(true); setChatInput("Show me all trucks between 12:00 and 12:30"); }} className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-[10px] text-sky-300">
              Trucks 12:00-12:30
            </button>
            <button onClick={() => { setChatOpen(true); setChatInput("Which colour vehicle was spotted?"); }} className="px-2 py-0.5 rounded bg-slate-800 hover:bg-slate-700 text-[10px] text-sky-300">
              Which Colour?
            </button>
          </div>
        </div>
      )}

      {/* Main Tactical Content: Live Monitor vs Clean, Self-Explanatory Alerts & Escalation Tab */}
      {mainTab === "alerts" ? (
        <div className="flex-1 grid lg:grid-cols-12 gap-4 p-4 max-w-[1600px] w-full mx-auto">
          {/* Left 4 Cols: Clean Alert Queue */}
          <div className="lg:col-span-4 rounded-xl border border-slate-800/90 bg-[#0A1120] p-4 flex flex-col gap-3 max-h-[calc(100vh-130px)] overflow-y-auto">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                  <AlertTriangle size={15} className="text-amber-400" /> Active Alerts ({alerts.length})
                </h2>
                <p className="text-[11px] text-slate-400 mt-0.5">Select an alert to review the story, scores, and take action.</p>
              </div>
            </div>
            {alerts.length === 0 ? (
              <div className="rounded-lg bg-[#060B16] border border-slate-800 p-6 text-center text-slate-400 text-xs">
                No alerts raised for the current video run.
              </div>
            ) : (
              alerts.map((a) => {
                const active = selectedAlert?.alert_id === a.alert_id;
                const rules = a.triggered_rules?.length ? a.triggered_rules : [a.rule_id];
                return (
                  <button
                    key={a.alert_id}
                    onClick={async () => setSelectedAlert(await api.alertDetail(a.alert_id, dataset))}
                    className={`text-left rounded-xl border p-3.5 space-y-2 transition ${active ? "border-sky-500/70 bg-sky-950/25 shadow-lg" : "border-slate-800 bg-[#060B16] hover:border-slate-700"}`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase ${a.severity === "high" ? "bg-red-500/20 text-red-300 border border-red-500/40" : "bg-amber-500/20 text-amber-300 border border-amber-500/40"}`}>
                        {a.severity}
                      </span>
                      <span className="text-[11px] text-slate-400 font-mono">
                        {a.zone.replace("_", " ")} · {a.dwell_time_seconds ?? 0}s
                      </span>
                    </div>
                    <div className="text-xs text-slate-100 font-medium leading-relaxed">{a.title}</div>
                    <div className="flex items-center justify-between gap-2 pt-1">
                      <div className="flex flex-wrap gap-1">
                        {rules.map((r) => (
                          <span key={r} className="px-2 py-0.5 rounded bg-slate-800/90 text-[10px] text-sky-300">
                            {humanRule(r)}
                          </span>
                        ))}
                      </div>
                      <span className="text-[10px] uppercase font-mono text-slate-400 shrink-0">{a.status}</span>
                    </div>
                  </button>
                );
              })
            )}
          </div>

          {/* Right 8 Cols: Self-Explanatory Investigation & Escalation */}
          <div className="lg:col-span-8 flex flex-col gap-4">
            {!selectedAlert ? (
              <div className="flex-1 rounded-xl border border-slate-800 bg-[#0A1120] flex flex-col items-center justify-center text-slate-400 gap-2 py-16">
                <Shield size={36} className="text-slate-600" />
                <div className="text-sm">Select an alert from the left queue to inspect details and escalate.</div>
              </div>
            ) : (
              <>
                {/* Card 1: Event Story, Why It Alerted, Recommended Action */}
                <div className="rounded-xl border border-slate-800 bg-[#0A1120] p-5 space-y-4">
                  <div className="flex flex-wrap items-start justify-between gap-3">
                    <div className="space-y-1.5">
                      <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400 font-mono">
                        <span className="px-2 py-0.5 rounded bg-slate-800 text-sky-300">{selectedAlert.alert_id}</span>
                        <span>Zone: <strong className="text-slate-200">{selectedAlert.zone.replace("_", " ")}</strong></span>
                        <span>·</span>
                        <span>Dwell Time: <strong className="text-amber-300">{selectedAlert.dwell_time_seconds ?? 0}s</strong></span>
                      </div>
                      <h2 className="text-base font-semibold text-white leading-snug">{selectedAlert.title}</h2>
                    </div>
                    <div className="flex items-center gap-2">
                      <span className={`px-2.5 py-1 rounded-full text-[11px] font-semibold uppercase ${selectedAlert.severity === "high" ? "bg-red-500/20 text-red-300 border border-red-500/40" : "bg-amber-500/20 text-amber-300 border border-amber-500/40"}`}>
                        {selectedAlert.severity} Priority
                      </span>
                      <span className="px-2.5 py-1 rounded-full text-[11px] font-mono uppercase bg-slate-800 text-slate-200 border border-slate-700">
                        {selectedAlert.status}
                      </span>
                    </div>
                  </div>

                  <div className="rounded-lg bg-[#060B16] border border-slate-800/90 p-3.5 space-y-2">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                      Why This Alert Fired
                    </div>
                    {(selectedAlert.triggered_rules?.length ? selectedAlert.triggered_rules : [selectedAlert.rule_id]).map((rid) => (
                      <div key={rid} className="flex flex-col sm:flex-row sm:items-center gap-2 text-xs">
                        <span className="px-2 py-0.5 rounded bg-sky-500/15 border border-sky-500/30 text-sky-300 font-medium shrink-0">
                          {humanRule(rid)}
                        </span>
                        <span className="text-slate-300">
                          {selectedAlert.rule_reasons?.[rid] || selectedAlert.rationale}
                        </span>
                      </div>
                    ))}
                  </div>

                  <div className="rounded-lg bg-amber-950/20 border border-amber-500/30 px-3.5 py-2.5 text-xs text-amber-200">
                    <strong className="text-amber-300 mr-1.5">Recommended Operator Action:</strong>
                    {selectedAlert.recommended_action}
                  </div>
                </div>

                {/* Card 2: Clear 2-Column SPS & ECS Breakdown */}
                <div className="grid md:grid-cols-2 gap-4">
                  <div className="rounded-xl border border-slate-800 bg-[#0A1120] p-4 space-y-3">
                    <div className="flex justify-between items-baseline">
                      <div>
                        <div className="font-semibold text-orange-300 text-xs">Security Pressure Score (SPS)</div>
                        <div className="text-[11px] text-slate-400">Context concern from persistence, zone, time & movement</div>
                      </div>
                      <span className="font-mono text-base font-bold text-orange-300">{selectedAlert.sps.toFixed(1)}<span className="text-[11px] text-slate-400">/100</span></span>
                    </div>
                    <div className="space-y-2">
                      {selectedAlert.sps_terms.map((t) => (
                        <div key={t.term} className="space-y-1">
                          <div className="flex justify-between text-[11px]">
                            <span className="text-slate-300">{t.term}</span>
                            <span className="font-mono text-slate-400">{t.value} × {t.weight} = <strong className="text-slate-200">{t.contribution}</strong></span>
                          </div>
                          <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                            <div className="h-full bg-orange-400 rounded-full" style={{ width: `${Math.min(100, t.value)}%` }} />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-[#0A1120] p-4 space-y-3">
                    <div className="flex justify-between items-baseline">
                      <div>
                        <div className="font-semibold text-sky-300 text-xs">Evidence Confidence Score (ECS)</div>
                        <div className="text-[11px] text-slate-400">Reliability & completeness of frames and telemetry</div>
                      </div>
                      <span className="font-mono text-base font-bold text-sky-300">{selectedAlert.ecs.toFixed(1)}<span className="text-[11px] text-slate-400">/100</span></span>
                    </div>
                    <div className="space-y-2">
                      {selectedAlert.ecs_terms.map((t) => (
                        <div key={t.term} className="space-y-1">
                          <div className="flex justify-between text-[11px]">
                            <span className="text-slate-300">{t.term}</span>
                            <span className="font-mono text-slate-400">{t.value} × {t.weight} = <strong className="text-slate-200">{t.contribution}</strong></span>
                          </div>
                          <div className="h-1.5 rounded-full bg-slate-800 overflow-hidden">
                            <div className="h-full bg-sky-400 rounded-full" style={{ width: `${Math.min(100, t.value)}%` }} />
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                </div>

                {/* Card 3: Operator Escalation & Supporting Video Frames */}
                <div className="grid md:grid-cols-2 gap-4">
                  <div className="rounded-xl border border-slate-800 bg-[#0A1120] p-4 space-y-3">
                    <div>
                      <div className="font-semibold text-slate-100 text-xs">Operator Decision & Escalation</div>
                      <div className="text-[11px] text-slate-400">Human operator remains final decision-maker.</div>
                    </div>
                    <input
                      value={opNote}
                      onChange={(e) => setOpNote(e.target.value)}
                      placeholder="Optional operator note (e.g. verified authorized staff)..."
                      className="w-full bg-[#060B16] border border-slate-700 rounded-lg px-3 py-2 text-xs"
                    />
                    <div className="flex flex-wrap gap-2">
                      <button onClick={() => handleOperatorAction("acknowledged")} className="px-3.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white font-semibold text-xs">Acknowledge</button>
                      <button onClick={() => handleOperatorAction("escalated")} className="px-3.5 py-1.5 rounded-lg bg-red-600 hover:bg-red-500 text-white font-semibold text-xs">Escalate</button>
                      <button onClick={() => handleOperatorAction("dismissed")} className="px-3.5 py-1.5 rounded-lg bg-slate-700 hover:bg-slate-600 text-white font-semibold text-xs">Dismiss</button>
                    </div>
                    {selectedAlert.operator_actions?.length > 0 && (
                      <div className="pt-2 border-t border-slate-800 space-y-1 max-h-24 overflow-y-auto">
                        {selectedAlert.operator_actions.map((act) => (
                          <div key={act.action_id} className="text-[11px] font-mono text-slate-300">
                            [{act.acted_at.slice(11, 19)}Z] <strong className="text-sky-300">{act.action_status.toUpperCase()}</strong> {act.operator_note ? `— ${act.operator_note}` : ""}
                          </div>
                        ))}
                      </div>
                    )}
                  </div>

                  <div className="rounded-xl border border-slate-800 bg-[#0A1120] p-4 space-y-3">
                    <div>
                      <div className="font-semibold text-slate-100 text-xs">
                        Supporting Evidence Frames ({selectedAlert.evidence_timeline?.length || selectedAlert.evidence_frame_ids?.length || 0})
                      </div>
                      <div className="text-[11px] text-slate-400">Click any frame to inspect its bounding boxes in Live Monitor.</div>
                    </div>
                    <div className="max-h-36 overflow-y-auto space-y-1.5">
                      {(selectedAlert.evidence_timeline || []).map((ev) => (
                        <button
                          key={ev.frame_id}
                          onClick={() => {
                            jumpToFrame(ev.frame_id);
                            setMainTab("monitor");
                          }}
                          className="w-full text-left px-3 py-1.5 rounded-lg bg-[#060B16] hover:bg-slate-800 border border-slate-800 text-[11px] font-mono text-slate-300 flex justify-between items-center"
                        >
                          <span className="text-sky-400">{ev.frame_id}</span>
                          <span className="text-slate-400">{ev.zone.replace("_", " ")} · {ev.timestamp.slice(11, 19)}Z</span>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              </>
            )}
          </div>
        </div>
      ) : (
      <div className="flex-1 grid lg:grid-cols-12 gap-3 p-3">
        {/* LEFT 8 COLS */}
        <div className="lg:col-span-8 flex flex-col gap-3">
          {/* HERO VIDEO + ANNOTATED VIEWPORT */}
          <div className="rounded-lg border border-slate-800 bg-[#0A1120] overflow-hidden shadow-xl">
            <div className="relative bg-black">
              {selectedFrame?.video_id ? (
                <div className="grid md:grid-cols-2 gap-0.5 bg-slate-900">
                  <div className="relative">
                    <img
                      src={
                        activeLive?.annotated_url ||
                        `/api/frames/${selectedFrame.frame_id}/image/annotated?dataset=${dataset}`
                      }
                      alt="Annotated YOLO11n Feed"
                      className="w-full h-[320px] object-contain bg-black"
                    />
                    <div className="absolute top-2 left-2 px-2 py-0.5 rounded bg-black/75 border border-sky-500/40 text-[10px] font-mono text-sky-300">
                      YOLO11N ANNOTATED · {selectedFrame.frame_id}
                    </div>
                  </div>
                  <div className="relative">
                    <video
                      ref={videoRef}
                      src={`/api/videos/${selectedFrame.video_id}/stream?dataset=${dataset}`}
                      onEnded={() => setIsPlaying(false)}
                      className="w-full h-[320px] object-contain bg-black"
                    />
                    <div className="absolute top-2 left-2 px-2 py-0.5 rounded bg-black/75 border border-amber-500/40 text-[10px] font-mono text-amber-300">
                      ZONE: {(selectedFrame.zone || zone).toUpperCase()}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="h-[300px] flex flex-col items-center justify-center text-slate-400 gap-2">
                  <Eye size={28} className="text-slate-600" />
                  <div>No video frames loaded — select a video and click <strong>Replay Live</strong> or <strong>Upload MP4</strong>.</div>
                </div>
              )}

              {/* Bottom-left HUD Telemetry Pill */}
              <div className="absolute bottom-2 left-2 rounded bg-black/80 border border-slate-700/80 px-2.5 py-1 font-mono text-[10px] text-slate-200 flex items-center gap-3">
                <span className="text-amber-300">SIMULATED TELEMETRY</span>
                <span>
                  {activeLive?.simulated_telemetry
                    ? `x=${activeLive.simulated_telemetry.x} y=${activeLive.simulated_telemetry.y} alt=${activeLive.simulated_telemetry.altitude}m`
                    : `status=${selectedFrame?.telemetry_status || "stored"}`}
                </span>
                {selectedFrame && vlmNotes[selectedFrame.frame_id] && (
                  <span className="text-sky-300 border-l border-slate-700 pl-2">
                    VLM: {vlmNotes[selectedFrame.frame_id]!.one_line_observation}
                  </span>
                )}
              </div>
            </div>

            {/* Media Transport & Scrubber Bar */}
            <div className="border-t border-slate-800 bg-[#080E1C] px-3 py-2 flex items-center gap-3">
              <button onClick={togglePlay} className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-100">
                {isPlaying ? <Pause size={13} /> : <Play size={13} />}
              </button>
              <button onClick={() => jumpToIndex(selectedIndex - 1)} className="p-1 rounded hover:bg-slate-800">
                <ChevronLeft size={14} />
              </button>
              <button onClick={() => jumpToIndex(selectedIndex + 1)} className="p-1 rounded hover:bg-slate-800">
                <ChevronRight size={14} />
              </button>
              <input
                type="range"
                min={0}
                max={Math.max(0, frames.length - 1)}
                value={selectedIndex}
                onChange={(e) => jumpToIndex(Number(e.target.value))}
                className="flex-1 accent-sky-400"
              />
              <span className="font-mono text-[11px] text-slate-300">
                {curSec}s / {totalSec}s · Frame {frames.length ? selectedIndex + 1 : 0}/{frames.length}
              </span>
            </div>

            {/* Real-Time Detected Objects (Bounding Boxes & Confidence %) */}
            <div className="border-t border-slate-800/80 bg-[#070C17] px-3 py-2 flex flex-wrap items-center gap-1.5">
              <span className="text-[10px] font-semibold uppercase tracking-wider text-slate-400 mr-1">
                Frame Detections ({(activeLive?.detections || selectedFrame?.detections || []).length}):
              </span>
              {(activeLive?.detections || selectedFrame?.detections || []).length > 0 ? (
                (activeLive?.detections || selectedFrame?.detections || []).map((d, i) => (
                  <span
                    key={`${d.class_name}-${i}`}
                    className="px-2 py-0.5 rounded bg-sky-950/60 border border-sky-500/30 font-mono text-[10px] text-sky-200"
                  >
                    {d.class_name}
                    {d.track_id != null ? ` #${d.track_id}` : ""} · {(d.confidence * 100).toFixed(1)}% · [
                    {Math.round(d.x_min)},{Math.round(d.y_min)},{Math.round(d.x_max)},{Math.round(d.y_max)}]
                  </span>
                ))
              ) : (
                <span className="text-[10px] text-slate-500">No objects detected in this frame.</span>
              )}
            </div>

            {runProgress && (
              <div className="border-t border-slate-800/70 bg-[#070C17] px-3 py-1.5 flex flex-wrap gap-1.5">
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

          {/* BOTTOM ROW: Detection Statistics + Behavior/Observation Insights */}
          <div className="grid md:grid-cols-12 gap-3">
            {/* Detection Statistics Card */}
            <div className="md:col-span-5 rounded-lg border border-slate-800 bg-[#0A1120] p-3 space-y-2.5">
              <div className="font-semibold text-slate-200 flex items-center justify-between">
                <span>Detection Statistics</span>
                <span className="text-[10px] text-slate-400 font-mono">REAL DB COUNTS</span>
              </div>
              <div className="grid grid-cols-2 gap-2">
                <div className="rounded bg-[#060B16] border border-slate-800 p-2 flex justify-between items-center">
                  <span className="text-slate-400">Detections</span>
                  <span className="text-base font-bold text-sky-300">{overview?.video_kpis.detection_instances ?? 0}</span>
                </div>
                <div className="rounded bg-[#060B16] border border-slate-800 p-2 flex justify-between items-center">
                  <span className="text-slate-400">Alerts Triggered</span>
                  <span className="text-base font-bold text-amber-400">{alerts.length}</span>
                </div>
                <div className="rounded bg-[#060B16] border border-slate-800 p-2 flex justify-between items-center">
                  <span className="text-slate-400">Observations</span>
                  <span className="text-base font-bold text-emerald-400">{observations.length}</span>
                </div>
                <div className="rounded bg-[#060B16] border border-slate-800 p-2 flex justify-between items-center">
                  <span className="text-slate-400">Events</span>
                  <span className="text-base font-bold text-slate-100">{overview?.kpis.total_events ?? 0}</span>
                </div>
              </div>
              <div className="h-24">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={spsChartData}>
                    <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                    <XAxis dataKey="idx" hide />
                    <YAxis domain={[0, 1]} hide />
                    <Tooltip />
                    <Line type="monotone" dataKey="sps" stroke="#F97316" strokeWidth={2} dot={false} />
                    <Line type="monotone" dataKey="ecs" stroke="#38BDF8" strokeWidth={1.5} dot={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Behavior Insights & Clickable Observation Log */}
            <div className="md:col-span-7 rounded-lg border border-slate-800 bg-[#0A1120] p-3 flex flex-col gap-2">
              <div className="flex items-center justify-between gap-2">
                <div className="flex gap-1">
                  <button
                    onClick={() => setBottomTab("insights")}
                    className={`px-2.5 py-1 rounded text-[11px] font-semibold ${bottomTab === "insights" ? "bg-sky-500/20 text-sky-300 border border-sky-500/40" : "text-slate-400 hover:bg-slate-800"}`}
                  >
                    SPS & Behavior Chart
                  </button>
                  <button
                    onClick={() => setBottomTab("log")}
                    className={`px-2.5 py-1 rounded text-[11px] font-semibold ${bottomTab === "log" ? "bg-sky-500/20 text-sky-300 border border-sky-500/40" : "text-slate-400 hover:bg-slate-800"}`}
                  >
                    Observation Log ({filteredObs.length})
                  </button>
                </div>
                {bottomTab === "log" && (
                  <input
                    value={searchQ}
                    onChange={(e) => setSearchQ(e.target.value)}
                    placeholder="Filter observations..."
                    className="bg-[#060B16] border border-slate-700 rounded px-2 py-0.5 text-[11px] w-44"
                  />
                )}
              </div>

              {bottomTab === "insights" ? (
                <div className="h-40">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={spsChartData}>
                      <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                      <XAxis dataKey="idx" stroke="#64748B" fontSize={10} />
                      <YAxis domain={[0, 1]} stroke="#64748B" fontSize={10} />
                      <Tooltip />
                      <Bar dataKey="sps" fill="#38BDF8" radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="max-h-40 overflow-y-auto">
                  <table className="w-full text-[11px] text-left">
                    <thead className="bg-[#060B16] text-slate-400 sticky top-0">
                      <tr>
                        <th className="p-1">Frame</th>
                        <th className="p-1">Zone</th>
                        <th className="p-1">Object / Track</th>
                        <th className="p-1">Activity</th>
                        <th className="p-1">SPS/ECS</th>
                      </tr>
                    </thead>
                    <tbody>
                      {filteredObs.slice(0, 50).map((o) => (
                        <tr
                          key={o.observation_id}
                          onClick={() => jumpToFrame(o.frame_id)}
                          className={`border-t border-slate-800/70 cursor-pointer hover:bg-slate-800/50 ${selectedFrame?.frame_id === o.frame_id ? "bg-sky-950/40" : ""}`}
                        >
                          <td className="p-1 font-mono text-sky-400">{o.frame_id}</td>
                          <td className="p-1">{o.zone}</td>
                          <td className="p-1 font-mono">
                            {o.class_name || o.object_category || "clear"}
                            {o.track_id != null ? ` #${o.track_id}` : ""}
                          </td>
                          <td className="p-1">{o.activity}</td>
                          <td className="p-1 font-mono">{o.sps != null ? `${(o.sps / 100).toFixed(2)} / ${((o.ecs || 0) / 100).toFixed(2)}` : "—"}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </div>

        {/* RIGHT RAIL (4 COLS): Object Tracking, Trajectory Heatmap, Object Types / Alert Why & Escalation */}
        <aside className="lg:col-span-4 flex flex-col gap-3">
          {/* 1. Object Tracking Summary */}
          <div className="rounded-lg border border-slate-800 bg-[#0A1120] p-3 space-y-2">
            <div className="font-semibold text-slate-200 flex items-center justify-between">
              <span>Object Tracking (Per-Frame Instances)</span>
              <span className="text-[10px] text-slate-400">{overview?.kpis.total_frames ?? 0} frames</span>
            </div>
            <div className="grid grid-cols-3 gap-2">
              <div className="rounded bg-[#060B16] border border-slate-800 p-2 flex items-center justify-between">
                <span className="flex items-center gap-1 text-slate-300"><User size={13} className="text-amber-300" /> People</span>
                <strong>{classCounts.person || 0}</strong>
              </div>
              <div className="rounded bg-[#060B16] border border-slate-800 p-2 flex items-center justify-between">
                <span className="flex items-center gap-1 text-slate-300"><Car size={13} className="text-sky-400" /> Vehicles</span>
                <strong>{(classCounts.car || 0) + (classCounts.truck || 0) + (classCounts.bus || 0)}</strong>
              </div>
              <div className="rounded bg-[#060B16] border border-slate-800 p-2 flex items-center justify-between">
                <span className="flex items-center gap-1 text-slate-300"><Bike size={13} className="text-emerald-400" /> Bikes</span>
                <strong>{classCounts.bicycle || 0}</strong>
              </div>
            </div>
          </div>

          {/* 2. Real Detection-Center Trajectory Heatmap */}
          <div className="rounded-lg border border-slate-800 bg-[#0A1120] p-3 space-y-1.5">
            <div className="font-semibold text-slate-200 flex justify-between items-center">
              <span>Detection Density Map</span>
              <span className="text-[10px] text-slate-400 font-mono">REAL BBOX CENTERS</span>
            </div>
            <canvas ref={heatmapRef} width={360} height={125} className="w-full rounded border border-slate-800" />
          </div>

          {/* 3. Object Types & Summary (Alerts moved to dedicated Alerts & Escalation tab) */}
          <div className="rounded-lg border border-slate-800 bg-[#0A1120] p-3 flex-1 flex flex-col gap-2">
            <div className="flex items-center justify-between border-b border-slate-800 pb-2">
              <span className="font-semibold text-slate-200">Object Types & Summary</span>
              <button
                onClick={() => setMainTab("alerts")}
                className="px-2 py-0.5 rounded text-[10px] font-semibold flex items-center gap-1 bg-amber-500/15 text-amber-300 border border-amber-500/30 hover:bg-amber-500/25"
              >
                <AlertTriangle size={10} /> {alerts.length} Alert(s) →
              </button>
            </div>
            <div className="space-y-2">
              <div className="text-[11px] text-slate-300 bg-[#060B16] border border-slate-800 rounded p-2">
                {overview?.summary}
              </div>
              {donutData.length ? (
                <div className="grid grid-cols-2 items-center">
                  <div className="h-36">
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Pie data={donutData} dataKey="value" nameKey="name" innerRadius={28} outerRadius={50} paddingAngle={2}>
                          {donutData.map((_, i) => (
                            <Cell key={i} fill={DONUT_COLORS[i % DONUT_COLORS.length]} />
                          ))}
                        </Pie>
                        <Tooltip />
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                  <div className="space-y-1 text-[11px]">
                    {donutData.map((d, i) => (
                      <div key={d.name} className="flex justify-between">
                        <span style={{ color: DONUT_COLORS[i % DONUT_COLORS.length] }}>● {d.name}</span>
                        <span className="font-mono">{d.pct}% ({d.value})</span>
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="text-slate-400 py-6 text-center">No object detections in active dataset.</div>
              )}
            </div>
          </div>
        </aside>
      </div>
      )}

      {/* Ask Sentinel Slide-Over */}
      {chatOpen && (
        <aside className="fixed right-4 bottom-4 w-96 max-w-[92vw] rounded-lg border border-sky-500/40 bg-[#080E1C] shadow-2xl p-3 space-y-2 z-50">
          <div className="flex justify-between items-center font-semibold text-sky-300">
            <span>Ask Sentinel (Read-Only)</span>
            <button onClick={() => setChatOpen(false)} className="text-slate-400 hover:text-white">✕</button>
          </div>
          <div className="max-h-56 overflow-y-auto space-y-2">
            {chatLog.map((c, i) => (
              <div key={i} className="rounded bg-[#0A1120] border border-slate-800 p-2 space-y-1">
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
              className="flex-1 bg-[#0A1120] border border-slate-700 rounded px-2 py-1 text-xs"
            />
            <button onClick={handleAsk} className="px-3 py-1 rounded bg-sky-500 text-slate-950 font-semibold text-xs">Ask</button>
          </div>
        </aside>
      )}
    </div>
  );
}
