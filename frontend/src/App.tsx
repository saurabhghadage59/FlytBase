import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Bike,
  Camera,
  Car,
  ChevronLeft,
  ChevronRight,
  Eye,
  MessageSquare,
  Pause,
  Play,
  Radio,
  Shield,
  Square,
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
  const [localVideoUrl, setLocalVideoUrl] = useState<string | null>(null);
  const [activeVideoId, setActiveVideoId] = useState<string | null>(null);
  const [mainTab, setMainTab] = useState<"upload_real" | "alerts">("upload_real");
  const [bottomTab, setBottomTab] = useState<"insights" | "log">("insights");

  // Real-only uploaded drone video state (zero sample/hardcoded data)
  const [realUploadFile, setRealUploadFile] = useState<File | null>(null);
  const [realLocation, setRealLocation] = useState<string>("");
  const [realStartTime, setRealStartTime] = useState<string>("");
  const [realAltitude, setRealAltitude] = useState<string>("");
  const [realZonePoly, setRealZonePoly] = useState<Array<[number, number]>>([]);
  const [realPreviewUrl, setRealPreviewUrl] = useState<string | null>(null);
  const [realLoading, setRealLoading] = useState<boolean>(false);
  const [realResult, setRealResult] = useState<Record<string, any> | null>(null);
  const [realError, setRealError] = useState<string | null>(null);
  const [selectedRealAlertIdx, setSelectedRealAlertIdx] = useState<number>(0);
  const [realProgressPct, setRealProgressPct] = useState<number>(0);
  const [objTypeFilter, setObjTypeFilter] = useState<string>("all");
  const [objSearch, setObjSearch] = useState<string>("");
  const [frameSearch, setFrameSearch] = useState<string>("");
  const [frameImportantOnly, setFrameImportantOnly] = useState<boolean>(true);
  const [ftsResults, setFtsResults] = useState<{ query: string; matches: any[]; message: string } | null>(null);
  const [modalFrameId, setModalFrameId] = useState<string | null>(null);
  const [highlightedTrackId, setHighlightedTrackId] = useState<string | null>(null);
  const realVideoContainerRef = useRef<HTMLDivElement | null>(null);
  const realVideoPlayerRef = useRef<HTMLVideoElement | null>(null);

  const [zonesCfg] = useState<Array<{ zone_id: string; display_name: string; polygon: number[][] }>>([]);
  const [chatOpen, setChatOpen] = useState(false);
  const [chatInput, setChatInput] = useState("");
  const [chatLog, setChatLog] = useState<ChatResponse[]>([]);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const videoOverlayRef = useRef<HTMLCanvasElement | null>(null);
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
        if (msg.video_id) setActiveVideoId(msg.video_id);
        if (msg.frame_id) {
          setSelectedFrameId(msg.frame_id);
          const newFrame: VideoFrame = {
            frame_id: msg.frame_id,
            video_id: msg.video_id,
            source_timestamp_ms: msg.source_timestamp_ms,
            timestamp: msg.simulated_telemetry?.timestamp,
            zone: msg.observation?.zone || msg.simulated_telemetry?.zone,
            object_category: msg.observation?.object_category,
            activity: msg.observation?.activity,
            description: msg.observation?.description,
            telemetry_status: "simulated",
            event_id: msg.event?.event_id || null,
            detection_count: msg.detections?.length || 0,
            detections: msg.detections || [],
          };
          setFrames((prev) =>
            prev.some((f) => f.frame_id === newFrame.frame_id) ? prev : [...prev, newFrame]
          );
          if (msg.observation) {
            const firstDet = msg.detections?.[0];
            const newObs: ObservationRow = {
              observation_id: msg.observation.observation_id,
              frame_id: msg.frame_id,
              timestamp: msg.simulated_telemetry?.timestamp || new Date().toISOString(),
              zone: msg.observation.zone,
              object_category: msg.observation.object_category,
              activity: msg.observation.activity,
              detector_confidence: firstDet ? firstDet.confidence : null,
              telemetry_status: "simulated",
              quality: "good",
              description: msg.observation.description,
              event_id: msg.event?.event_id || null,
              sps: msg.event?.sps ?? null,
              ecs: msg.event?.ecs ?? null,
              severity_band: msg.event?.severity_band ?? null,
              track_id: firstDet?.track_id ?? null,
              class_name: firstDet?.class_name ?? null,
              detection_id: firstDet?.detection_id ?? null,
            };
            setObservations((prev) =>
              prev.some((o) => o.observation_id === newObs.observation_id) ? prev : [...prev, newObs]
            );
          }
        }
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

  const handleStartLiveReplay = async (overrideFile?: File) => {
    const fileToUse = overrideFile ?? uploadFile;
    setError(null);
    setLiveFrames([]);
    setVlmNotes({});
    setFrames([]);
    setObservations([]);
    setAlerts([]);
    setSelectedAlert(null);
    setSelectedFrameId(null);
    setActiveVideoId(null);
    setOverview(null);
    try {
      let sourceKind: "sample" | "uploaded" = "sample";
      let sourceName = chosenSample;
      if (fileToUse) {
        const up = await api.uploadVideo(fileToUse, JSON.stringify({ simulated: true, zone }));
        sourceKind = "uploaded";
        sourceName = up.upload_name;
      } else {
        setLocalVideoUrl((prev) => {
          if (prev) URL.revokeObjectURL(prev);
          return null;
        });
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

  // Draw live bounding-box brackets, zone polygons, and SPS/ECS overlay on the running video
  const drawVideoOverlay = () => {
    const video = videoRef.current;
    const canvas = videoOverlayRef.current;
    if (!video || !canvas) return;
    const vw = video.videoWidth || 1280;
    const vh = video.videoHeight || 720;
    if (canvas.width !== vw || canvas.height !== vh) {
      canvas.width = vw;
      canvas.height = vh;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.clearRect(0, 0, vw, vh);

    // Zone polygons
    for (const z of zonesCfg) {
      const pts = z.polygon || [];
      if (pts.length < 3) continue;
      const isNorm = pts.every(([x, y]) => x <= 1.0 && y <= 1.0);
      ctx.save();
      ctx.beginPath();
      pts.forEach(([px, py], i) => {
        const x = isNorm ? px * vw : px;
        const y = isNorm ? py * vh : py;
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();
      const activeZ = z.zone_id === zone;
      ctx.strokeStyle = activeZ ? "rgba(245, 158, 11, 0.75)" : "rgba(56, 189, 248, 0.25)";
      ctx.lineWidth = activeZ ? 2 : 1;
      ctx.stroke();
      ctx.restore();
    }

    // Match detections to current video timestamp (fallback to activeLive / selectedFrame)
    const curMs = (video.currentTime || 0) * 1000;
    let matchedFrame: VideoFrame | null = selectedFrame;
    if (frames.length > 0) {
      let bestDiff = Infinity;
      for (const f of frames) {
        const diff = Math.abs((f.source_timestamp_ms ?? 0) - curMs);
        if (diff < bestDiff) {
          bestDiff = diff;
          matchedFrame = f;
        }
      }
    }
    const dets = matchedFrame?.detections || activeLive?.detections || [];
    for (const d of dets) {
      const imgW = d.image_width || vw;
      const imgH = d.image_height || vh;
      const sx = vw / imgW;
      const sy = vh / imgH;
      const x1 = d.x_min * sx;
      const y1 = d.y_min * sy;
      const x2 = d.x_max * sx;
      const y2 = d.y_max * sy;
      const boxW = Math.max(4, x2 - x1);
      const boxH = Math.max(4, y2 - y1);
      const isPerson = d.class_name === "person";
      const color = isPerson ? "#22C55E" : "#38BDF8";

      // Subtle fill + crisp corner brackets
      ctx.strokeStyle = color;
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x1, y1, boxW, boxH);
      const cLen = Math.min(18, boxW * 0.28, boxH * 0.28);
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(x1, y1 + cLen); ctx.lineTo(x1, y1); ctx.lineTo(x1 + cLen, y1);
      ctx.moveTo(x2 - cLen, y1); ctx.lineTo(x2, y1); ctx.lineTo(x2, y1 + cLen);
      ctx.moveTo(x1, y2 - cLen); ctx.lineTo(x1, y2); ctx.lineTo(x1 + cLen, y2);
      ctx.moveTo(x2 - cLen, y2); ctx.lineTo(x2, y2); ctx.lineTo(x2, y2 - cLen);
      ctx.stroke();

      const label = `${d.class_name.toUpperCase()}${d.track_id != null ? ` #${d.track_id}` : ""} ${(d.confidence * 100).toFixed(0)}%`;
      ctx.font = "bold 14px monospace";
      const tw = ctx.measureText(label).width + 12;
      const ty = Math.max(22, y1);
      ctx.fillStyle = "rgba(5, 9, 18, 0.88)";
      ctx.fillRect(x1, ty - 22, tw, 22);
      ctx.fillStyle = color;
      ctx.fillText(label, x1 + 6, ty - 6);
    }
  };

  useEffect(() => {
    drawVideoOverlay();
  }, [selectedFrame, frames, liveFrames, zonesCfg, zone]);

  const runRealUploadAnalysis = async (
    fileToRun: File | null = realUploadFile,
    polyOverride: Array<[number, number]> = realZonePoly
  ) => {
    if (!fileToRun) return;
    setRealLoading(true);
    setRealError(null);
    setRealResult(null);
    setFtsResults(null);
    setFrameSearch("");
    try {
      const fd = new FormData();
      fd.append("file", fileToRun);
      fd.append("location", realLocation.trim());
      fd.append("start_time", realStartTime.trim());
      fd.append("altitude", realAltitude.trim());
      fd.append("zone_polygon", polyOverride.length >= 3 ? JSON.stringify(polyOverride) : "");
      const res = await fetch("/api/upload-analyze", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.detail || `Upload analysis failed (${res.status})`);
      }
      setRealResult(data);
    } catch (e) {
      setRealError(e instanceof Error ? e.message : "Upload analysis failed.");
    } finally {
      setRealLoading(false);
    }
  };

  useEffect(() => {
    if (!realLoading) {
      setRealProgressPct(realResult ? 100 : 0);
      return;
    }
    setRealProgressPct(8);
    const id = window.setInterval(() => {
      setRealProgressPct((p) => (p >= 92 ? 92 : p + 4));
    }, 600);
    return () => window.clearInterval(id);
  }, [realLoading, realResult]);

  const jumpRealVideoTo = (seconds: number) => {
    const v = realVideoPlayerRef.current;
    if (!v) return;
    v.currentTime = Math.max(0, seconds);
    v.play().catch(() => {});
  };

  const runFrameFtsSearch = async (queryText: string) => {
    if (!realResult?.run_id) return;
    if (!queryText.trim()) {
      setFtsResults(null);
      return;
    }
    try {
      const r = await fetch(`/api/upload-runs/${realResult.run_id}/search?q=${encodeURIComponent(queryText.trim())}`);
      if (!r.ok) return;
      setFtsResults(await r.json());
    } catch {
      // ignore transient error
    }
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
              onClick={() => setMainTab("upload_real")}
              className={`px-2.5 py-1 rounded text-[11px] font-semibold transition ${mainTab === "upload_real" ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40" : "text-slate-400 hover:text-slate-200"}`}
            >
              Upload Drone Video (Real)
            </button>
            <button
              onClick={() => setMainTab("alerts")}
              className={`px-2.5 py-1 rounded text-[11px] font-semibold flex items-center gap-1 transition ${mainTab === "alerts" ? "bg-amber-500/20 text-amber-300 border border-amber-500/40" : "text-slate-400 hover:text-slate-200"}`}
            >
              <AlertTriangle size={11} /> Alerts ({(realResult?.alerts?.length || 0) + (realResult?.key_moment_alerts?.length || 0)})
            </button>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-1.5">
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

      {/* Main Content: Full-Width Video + Counts/Alerts/VLM/Scores Below */}
      {mainTab === "upload_real" ? (
        <div className="flex-1 flex flex-col gap-3 p-3 max-w-[1600px] w-full mx-auto">
          {/* Compact Upload Controls Bar (No zone tabs) */}
          <div className="rounded-lg border border-slate-800 bg-[#0A1120] px-3 py-2 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2">
              <label className="cursor-pointer px-3 py-1 rounded bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold flex items-center gap-1.5 text-[11px]">
                <Upload size={12} /> {realUploadFile ? realUploadFile.name.slice(0, 24) : "Upload Drone Video"}
                <input
                  type="file"
                  accept=".mp4,.avi,.mov,.mkv"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0] || null;
                    if (!f) return;
                    setRealUploadFile(f);
                    setRealPreviewUrl((prev) => {
                      if (prev) URL.revokeObjectURL(prev);
                      return URL.createObjectURL(f);
                    });
                    void runRealUploadAnalysis(f, []);
                  }}
                />
              </label>
              <input
                type="text"
                value={realLocation}
                onChange={(e) => setRealLocation(e.target.value)}
                placeholder="Location (blank = unknown)"
                className="bg-[#060B16] border border-slate-700 rounded px-2 py-1 text-[11px] text-slate-100 w-44"
              />
              <input
                type="text"
                value={realStartTime}
                onChange={(e) => setRealStartTime(e.target.value)}
                placeholder="Time HH:MM (blank = unknown)"
                className="bg-[#060B16] border border-slate-700 rounded px-2 py-1 text-[11px] text-slate-100 w-44"
              />
              <input
                type="text"
                value={realAltitude}
                onChange={(e) => setRealAltitude(e.target.value)}
                placeholder="Altitude m (blank = unknown)"
                className="bg-[#060B16] border border-slate-700 rounded px-2 py-1 text-[11px] text-slate-100 w-44"
              />
              {realUploadFile && (
                <button
                  onClick={() => void runRealUploadAnalysis()}
                  disabled={realLoading}
                  className="px-2.5 py-1 rounded bg-sky-500 hover:bg-sky-400 disabled:opacity-50 text-slate-950 font-semibold text-[11px]"
                >
                  {realLoading ? "Processing (~5 FPS)..." : "Re-Analyze"}
                </button>
              )}
            </div>
            <div className="flex items-center gap-2 text-[10px] font-mono text-slate-400">
              <span>VisDrone YOLO11m (imgsz=960, person_conf=0.20, tiled + ByteTrack)</span>
            </div>
          </div>

          {realError && (
            <div className="rounded-lg border border-rose-500/50 bg-rose-950/40 px-3 py-2 text-rose-200">
              {realError}
            </div>
          )}

          {/* FULL-WIDTH VIDEO VIEWPORT WITH FULL-SCREEN BUTTON */}
          <div
            ref={realVideoContainerRef}
            className="rounded-lg border border-slate-800 bg-[#0A1120] overflow-hidden shadow-xl w-full"
          >
            <div className="px-3 py-1.5 border-b border-slate-800 bg-[#080E1C] flex items-center justify-between text-[11px]">
              <span className="font-mono text-sky-300">
                {realResult ? `ANNOTATED · ${realResult.model}` : "UPLOADED VIDEO"}
              </span>
              <button
                onClick={() => {
                  const el = realVideoContainerRef.current;
                  if (!el) return;
                  if (document.fullscreenElement) {
                    void document.exitFullscreen();
                  } else {
                    void el.requestFullscreen();
                  }
                }}
                className="px-2.5 py-0.5 rounded border border-slate-700 bg-[#060B16] hover:bg-slate-800 text-slate-200 text-[10px] font-semibold"
              >
                Full Screen
              </button>
            </div>
            <div className="relative bg-black w-full flex items-center justify-center">
              {realLoading ? (
                <div className="w-full aspect-video max-h-[65vh] flex flex-col items-center justify-center gap-2 text-center p-6">
                  <div className="text-sky-300 font-mono text-xs">
                    Running VisDrone YOLO11m overlapping 2x2 tiles (imgsz=960, person conf=0.20) + ByteTrack at ~5 FPS...
                  </div>
                  <div className="text-[11px] text-slate-400">
                    Encoding annotated MP4, scoring tracks, and analyzing tracked crops with Vision Model.
                  </div>
                </div>
              ) : realResult ? (
                <video
                  ref={realVideoPlayerRef}
                  key={realResult.annotated_video_url}
                  src={realResult.annotated_video_url}
                  autoPlay
                  muted
                  playsInline
                  loop
                  controls
                  className="w-full aspect-video max-h-[75vh] object-contain bg-black"
                />
              ) : realPreviewUrl ? (
                <video
                  ref={realVideoPlayerRef}
                  src={realPreviewUrl}
                  autoPlay
                  muted
                  playsInline
                  loop
                  controls
                  className="w-full aspect-video max-h-[75vh] object-contain bg-black"
                />
              ) : (
                <div className="w-full aspect-video max-h-[55vh] flex flex-col items-center justify-center text-slate-400 gap-2 px-6 text-center">
                  <Eye size={28} className="text-emerald-400" />
                  <div className="text-slate-200 font-semibold">
                    Upload a drone video to run VisDrone YOLO11m (tiled) + ByteTrack analysis.
                  </div>
                  <div className="text-[11px] text-slate-400">
                    Zero sample or hard-coded results are shown here. Location and time default to &quot;unknown&quot; unless provided.
                  </div>
                </div>
              )}
            </div>
            {realLoading && (
              <div className="border-t border-slate-800 bg-[#080E1C] px-3 py-2 space-y-1">
                <div className="flex justify-between text-[10px] font-mono text-sky-300">
                  <span>Analyzing uploaded video (VisDrone YOLO11m + ByteTrack + Context Log)...</span>
                  <span>{realProgressPct}%</span>
                </div>
                <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                  <div
                    className="h-full bg-sky-400 transition-all duration-300"
                    style={{ width: `${realProgressPct}%` }}
                  />
                </div>
              </div>
            )}
            {!realLoading && realResult && (
              <div className="border-t border-slate-800 bg-[#080E1C] px-3 py-1.5 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-slate-300">
                <span>
                  Video ID: <strong>{realResult.video_id}</strong> · Location: <strong>{realResult.location}</strong> · Time: <strong>{realResult.start_time}</strong> · Alt: <strong>{realResult.altitude}</strong>
                </span>
                <span>
                  {realResult.counts.frames_processed} frames (~5 FPS) · {realResult.counts.unique_tracks} unique tracks
                </span>
              </div>
            )}
          </div>

          {/* BELOW: ALERTS AND ANALYSIS (HIDDEN UNTIL ANALYSIS COMPLETES) */}
          {!realLoading && realResult && (() => {
            const actLog: any[] = realResult.activity_log || [];
            const actByTidMap = new Map(actLog.map((r: any) => [String(r.track_id), r]));
            const peopleTracks = actLog.filter((r) => r.type === "person").length;
            const bikeTracks = actLog.filter((r) => r.type === "bike" || r.type === "bicycle").length;
            const carTracks = actLog.filter((r) => r.type === "car" || r.type === "van").length;
            const truckTracks = actLog.filter((r) => r.type === "truck" || r.type === "bus").length;

            const combinedAlerts: any[] = [
              ...(realResult.key_moment_alerts || []).map((ka: any, i: number) => ({
                id: `KM-${i + 1}`,
                severity: (ka.severity || "medium").toLowerCase(),
                rule: ka.rule,
                timeRange: (ka.frames || []).join(" → ") || "key moment",
                objectId: (ka.track_ids || []).map((t: any) => `#${t}`).join(", "),
                colour: ka.colour || "unknown",
                description: ka.description,
                snapshot: ka.snapshot_url || null,
                sps: Number(ka.sps ?? 0),
                ecs: Number(ka.ecs ?? 0),
                sps_terms: ka.sps_terms || {},
                ecs_terms: ka.ecs_terms || {},
                needs_review: Boolean(ka.needs_review),
                recommended_action: ka.recommended_action,
                time_seconds: Number(ka.time_seconds ?? 0),
              })),
              ...(realResult.alerts || []).map((a: any) => ({
                id: a.alert_id,
                severity: (a.severity || "low").toLowerCase(),
                rule: a.rule || (a.rules_fired || []).join(","),
                timeRange: a.time_range || `${a.first_seen} → ${a.last_seen}`,
                objectId: (a.track_ids || [a.track_id]).map((t: any) => `#${t}`).join(", ") + ` (${a.object_class})`,
                colour: a.colour || "unclear",
                description: a.reason,
                snapshot: a.snapshot_url || a.best_snapshot || null,
                sps: Number(a.sps ?? 0),
                ecs: Number(a.ecs ?? 0),
                sps_terms: a.sps_terms || {},
                ecs_terms: a.ecs_terms || {},
                needs_review: Boolean(a.needs_review),
                recommended_action: a.recommended_action || "Inspect frame snapshot and verify track activity.",
                time_seconds: Number(a.time_seconds ?? 0),
                peak_people_count: a.peak_people_count ?? null,
              })),
            ].sort((a, b) => b.sps - a.sps);

            const sevCounts = {
              high: combinedAlerts.filter((a) => a.severity === "high").length,
              medium: combinedAlerts.filter((a) => a.severity === "medium").length,
              low: combinedAlerts.filter((a) => a.severity === "low").length,
            };

            const filteredTracks = actLog.filter((r) => {
              if (objTypeFilter !== "all" && r.type !== objTypeFilter) return false;
              if (!objSearch.trim()) return true;
              const q = objSearch.toLowerCase();
              return (
                String(r.track_id).toLowerCase().includes(q) ||
                String(r.type).toLowerCase().includes(q) ||
                String(r.colour).toLowerCase().includes(q) ||
                String(r.activity).toLowerCase().includes(q)
              );
            });

            const indexedFrames: any[] = (realResult.frame_index || []).filter((f: any) => {
              if (frameImportantOnly && !f.important) return false;
              if (!frameSearch.trim()) return true;
              const q = frameSearch.toLowerCase();
              const objStr = (f.objects || [])
                .map((o: any) => `${o.type} ${o.colour} ${o.activity} #${o.track_id}`)
                .join(" ")
                .toLowerCase();
              return (
                String(f.time).toLowerCase().includes(q) ||
                String(f.frame_id).toLowerCase().includes(q) ||
                objStr.includes(q)
              );
            });

            const ruleLabel = (code: string) => {
              const map: Record<string, string> = {
                A: "Night Person",
                B: "Gate / Restricted",
                C: "Person Near Vehicle",
                D: "Group Running",
                E: "Repeat Vehicle",
              };
              return map[code] ? `Rule ${code} · ${map[code]}` : `Rule ${code}`;
            };

            const formatColours = (raw: string) => {
              const parts = String(raw || "")
                .split(",")
                .map((s) => s.trim())
                .filter(Boolean);
              const known = Array.from(
                new Set(parts.filter((p) => !["unclear", "unknown", ""].includes(p.toLowerCase())))
              );
              return known.length > 0 ? known.join(", ") : "";
            };

            const alertPlainTitle = (al: any) => {
              const trs = String(al.timeRange || "").replace(/\s*→\s*|\s*->\s*/g, "-");
              const rawIds = String(al.objectId || "").split("(")[0].split(",").filter((x) => x.trim());
              const cnt = Number(al.peak_people_count || rawIds.length || 1);
              if (al.rule === "D") return `${cnt} people running, ${trs} (peak ${cnt})`;
              if (al.rule === "A") return `Person at night - ${trs}`;
              if (al.rule === "B") return `Person at gate or restricted area - ${trs}`;
              if (al.rule === "C") return `Person near vehicle - ${trs}`;
              if (al.rule === "E") return `Repeat vehicle visits - ${trs}`;
              return `${ruleLabel(al.rule)} - ${trs}`;
            };

            const formatObjectIds = (raw: string, maxShow = 4) => {
              const s = String(raw || "");
              const match = s.match(/^(.*?)\s*(\([^)]+\))$/);
              const idsPart = match ? match[1] : s;
              const suffix = match ? ` ${match[2]}` : "";
              const ids = idsPart.split(",").map((x) => x.trim()).filter(Boolean);
              if (ids.length <= maxShow) return { short: s, full: s, count: ids.length };
              return {
                short: `${ids.slice(0, maxShow).join(", ")} +${ids.length - maxShow} more${suffix}`,
                full: s,
                count: ids.length,
              };
            };

            return (
              <div className="space-y-4">
                <h2 className="text-sm font-bold text-slate-100 uppercase tracking-wider border-b border-slate-800 pb-2">
                  Alerts and Analysis
                </h2>

                {/* 1. SUMMARY */}
                <div className="rounded-lg border border-slate-800 bg-[#0A1120] p-4 space-y-3">
                  <div className="text-xs font-semibold text-sky-300">1. Summary</div>
                  <p className="text-xs text-slate-200">
                    Processed {realResult.counts.frames_processed} frames from {realResult.video_name} at {realResult.location}; tracked {peopleTracks} people, {bikeTracks} bikes, {carTracks} cars, and {truckTracks} trucks, with {combinedAlerts.length} alert(s).
                  </p>
                  <div className="grid grid-cols-2 sm:grid-cols-7 gap-2 text-center">
                    {[
                      { label: "People", key: "person", uniq: peopleTracks, cls: "text-emerald-300" },
                      { label: "Bikes", key: "bike", uniq: bikeTracks, cls: "text-sky-300" },
                      { label: "Cars", key: "car", uniq: carTracks, cls: "text-amber-300" },
                      { label: "Trucks", key: "truck", uniq: truckTracks, cls: "text-purple-300" },
                    ].map((c) => {
                      const cc = realResult.counts?.class_counts?.[c.key];
                      const maxOnce = cc?.most_visible_at_once ?? c.uniq;
                      const estUniq = cc?.estimated_unique ?? c.uniq;
                      return (
                        <div key={c.key} className="rounded bg-[#060B16] border border-slate-800 p-2 space-y-0.5">
                          <div className="text-[10px] font-semibold text-slate-300">{c.label}</div>
                          <div className={`text-sm font-bold ${c.cls}`}>
                            {maxOnce} <span className="text-[9px] font-normal text-slate-400">at once</span>
                          </div>
                          <div className="text-[10px] text-slate-400">
                            Est. unique: <strong className="text-slate-200">{estUniq}</strong>
                          </div>
                        </div>
                      );
                    })}
                    <div className="rounded bg-[#060B16] border border-rose-500/30 p-2">
                      <div className="text-[10px] text-rose-300">High Alerts</div>
                      <div className="text-base font-bold text-rose-400">{sevCounts.high}</div>
                    </div>
                    <div className="rounded bg-[#060B16] border border-amber-500/30 p-2">
                      <div className="text-[10px] text-amber-300">Medium Alerts</div>
                      <div className="text-base font-bold text-amber-300">{sevCounts.medium}</div>
                    </div>
                    <div className="rounded bg-[#060B16] border border-slate-700 p-2">
                      <div className="text-[10px] text-slate-400">Low Alerts</div>
                      <div className="text-base font-bold text-slate-200">{sevCounts.low}</div>
                    </div>
                  </div>
                </div>

                {/* 2. ALERT CARDS (HIGHEST SPS FIRST) */}
                <div className="rounded-xl border border-slate-800 bg-[#0A1120] p-4 space-y-4">
                  <div className="flex items-center justify-between">
                    <div className="text-xs font-semibold uppercase tracking-wider text-rose-300">
                      2. Alert Cards ({combinedAlerts.length})
                    </div>
                    {combinedAlerts.length > 0 && (
                      <span className="text-[11px] text-slate-400">
                        Click any alert card to jump video to event start
                      </span>
                    )}
                  </div>
                  {combinedAlerts.length === 0 ? (
                    <div className="rounded-lg bg-[#060B16] border border-slate-800 p-4 text-xs text-slate-400">
                      No alerts raised for this video.
                    </div>
                  ) : (
                    <div className={`grid gap-4 ${combinedAlerts.length > 1 ? "lg:grid-cols-2" : "grid-cols-1"}`}>
                      {combinedAlerts.map((al) => {
                        const objInfo = formatObjectIds(al.objectId, 4);
                        const colourSummary = formatColours(al.colour);
                        const spsPct = Math.min(100, Math.max(0, Math.round(al.sps * 100)));
                        const ecsPct = Math.min(100, Math.max(0, Math.round(al.ecs * 100)));
                        return (
                          <div
                            key={al.id}
                            onClick={() => jumpRealVideoTo(al.time_seconds)}
                            className="cursor-pointer rounded-xl border border-slate-700/80 hover:border-sky-500/70 bg-[#060B16] p-4 space-y-3.5 transition shadow-sm"
                          >
                            {/* Top Meta Row */}
                            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800/80 pb-2.5">
                              <div className="flex flex-wrap items-center gap-2">
                                <span className={`px-2.5 py-0.5 rounded-full text-[11px] font-bold uppercase tracking-wide ${
                                  al.severity === "high"
                                    ? "bg-rose-500/20 text-rose-300 border border-rose-500/40"
                                    : al.severity === "medium"
                                    ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                                    : "bg-slate-700/70 text-slate-200 border border-slate-600/60"
                                }`}>
                                  {al.severity}
                                </span>
                                <span className="px-2.5 py-0.5 rounded-md bg-slate-800/80 text-slate-200 text-[11px] font-medium">
                                  {ruleLabel(al.rule)}
                                </span>
                                <span className="font-mono text-[11px] text-slate-400">
                                  {al.timeRange}
                                </span>
                                <button
                                  type="button"
                                  onClick={(e) => {
                                    e.stopPropagation();
                                    jumpRealVideoTo(al.time_seconds);
                                  }}
                                  className="px-2 py-0.5 rounded bg-emerald-500/20 hover:bg-emerald-500/30 border border-emerald-500/40 text-emerald-300 text-[10px] font-semibold"
                                >
                                  ▶ Play from {String(al.timeRange || "00:00.0").split(" ")[0]}
                                </button>
                              </div>
                              {al.needs_review && (
                                <span className="px-2.5 py-0.5 rounded-full bg-rose-500/15 border border-rose-500/30 text-rose-300 text-[11px] font-medium">
                                  Needs Review
                                </span>
                              )}
                            </div>

                            {/* Body: Snapshot + Summary */}
                            <div className="flex flex-col sm:flex-row gap-4 items-start">
                              {al.snapshot && (
                                <div className="relative shrink-0 group">
                                  <img
                                    src={al.snapshot}
                                    alt={alertPlainTitle(al)}
                                    className="w-40 h-24 object-cover rounded-lg border border-slate-700 group-hover:border-sky-400 transition"
                                  />
                                  <span className="absolute bottom-1 right-1 px-1.5 py-0.5 rounded bg-black/75 text-[9px] text-slate-200 font-mono">
                                    Jump ▶
                                  </span>
                                </div>
                              )}
                              <div className="flex-1 space-y-2 text-xs min-w-0">
                                <div className="flex flex-wrap items-baseline gap-x-3 gap-y-1">
                                  <span className="font-semibold text-slate-100 text-sm">
                                    {alertPlainTitle(al)}
                                  </span>
                                  {colourSummary && (
                                    <span className="text-[11px] text-slate-400">
                                      Observed colours: <span className="text-slate-200">{colourSummary}</span>
                                    </span>
                                  )}
                                </div>
                                <p className="text-slate-200 leading-relaxed">
                                  <strong className="text-slate-300">Why:</strong> {al.description}
                                </p>
                                <div className="rounded-md bg-sky-500/10 border border-sky-500/20 px-3 py-1.5 text-[11px] text-sky-200">
                                  <strong className="text-sky-300">Recommended action:</strong> {al.recommended_action}
                                </div>
                              </div>
                            </div>

                            {/* Score Bars */}
                            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-1">
                              <div className="rounded-lg bg-[#0A1120] border border-slate-800/80 px-3 py-2 space-y-1">
                                <div className="flex items-center justify-between text-[11px]">
                                  <span className="text-slate-400">Security Pressure (SPS)</span>
                                  <span className="font-mono font-bold text-orange-300">{al.sps.toFixed(2)}</span>
                                </div>
                                <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                                  <div className="h-full rounded-full bg-orange-400" style={{ width: `${spsPct}%` }} />
                                </div>
                              </div>
                              <div className="rounded-lg bg-[#0A1120] border border-slate-800/80 px-3 py-2 space-y-1">
                                <div className="flex items-center justify-between text-[11px]">
                                  <span className="text-slate-400">Evidence Confidence (ECS)</span>
                                  <span className="font-mono font-bold text-sky-300">{al.ecs.toFixed(2)}</span>
                                </div>
                                <div className="h-1.5 w-full rounded-full bg-slate-800 overflow-hidden">
                                  <div className="h-full rounded-full bg-sky-400" style={{ width: `${ecsPct}%` }} />
                                </div>
                              </div>
                            </div>

                            {/* Collapsible Details: Track IDs, Colours & Score Breakdown */}
                            <details onClick={(e) => e.stopPropagation()} className="text-[11px] text-slate-400">
                              <summary className="cursor-pointer text-slate-300 hover:text-sky-300 select-none">
                                Details (track IDs, colours &amp; score breakdown)
                              </summary>
                              <div className="mt-2 space-y-2 rounded-lg bg-[#0A1120] p-3 border border-slate-800">
                                <div className="text-[11px] text-slate-300">
                                  <span className="text-slate-400">Track IDs:</span>{" "}
                                  <span className="font-mono">{objInfo.full}</span>
                                </div>
                                <div className="text-[11px] text-slate-300">
                                  <span className="text-slate-400">Raw colours:</span>{" "}
                                  <span>{al.colour || "unclear"}</span>
                                </div>
                                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 font-mono text-[11px]">
                                  <div>
                                    <div className="text-[10px] uppercase text-orange-300/90 mb-1">SPS Terms</div>
                                    <div className="flex flex-wrap gap-1.5">
                                      {["P", "Z", "T", "R", "M"].map((k) => {
                                        const t = al.sps_terms?.[k];
                                        const label = t && typeof t === "object" ? `${k}: ${t.value} (+${t.contribution})` : `${k}: ${t ?? 0}`;
                                        return (
                                          <span key={k} className="px-2 py-0.5 rounded bg-[#060B16] border border-slate-800 text-slate-200">
                                            {label}
                                          </span>
                                        );
                                      })}
                                    </div>
                                  </div>
                                  <div>
                                    <div className="text-[10px] uppercase text-sky-300/90 mb-1">ECS Terms</div>
                                    <div className="flex flex-wrap gap-1.5">
                                      {["V", "C", "T", "Q"].map((k) => {
                                        const t = al.ecs_terms?.[k];
                                        const label = t && typeof t === "object" ? `${k}: ${t.value} (+${t.contribution})` : `${k}: ${t ?? 0}`;
                                        return (
                                          <span key={k} className="px-2 py-0.5 rounded bg-[#060B16] border border-slate-800 text-slate-200">
                                            {label}
                                          </span>
                                        );
                                      })}
                                    </div>
                                  </div>
                                </div>
                              </div>
                            </details>
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {realResult.decision_report && (() => {
                    const dr = realResult.decision_report;
                    const alertRaised = String(dr.headline || "").toLowerCase().includes("alert raised");
                    const vlmCandidates: string[] = [
                      ...(realResult.key_moment_vlm?.log_sentences || []),
                      String(realResult.vlm_analysis?.summary || ""),
                    ]
                      .map((s: string) => String(s).replace(/,\s*\d{2}:\d{2}(\.\d+)?$/, "").trim())
                      .filter((s: string) => s && !s.toLowerCase().includes("mixed unclear") && s.toLowerCase() !== "unclear");
                    const geminiSceneSentence = vlmCandidates[0] || "";
                    return (
                      <div className="rounded-xl bg-[#060B16] border border-slate-800 p-4 space-y-3 text-xs">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <div className="flex items-center gap-2">
                            <span className="font-semibold text-slate-100">Alert Decision Report</span>
                            <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase ${
                              alertRaised
                                ? "bg-rose-500/20 text-rose-300 border border-rose-500/30"
                                : "bg-slate-800 text-slate-300 border border-slate-700"
                            }`}>
                              {dr.headline}
                            </span>
                          </div>
                        </div>

                        <ul className="space-y-1.5 text-slate-200">
                          {(dr.sentences || []).map((s: string, i: number) => (
                            <li key={i} className="flex items-start gap-2">
                              <span className="mt-1.5 h-1.5 w-1.5 rounded-full bg-sky-400 shrink-0" />
                              <span className="leading-relaxed">{s}</span>
                            </li>
                          ))}
                        </ul>

                        {geminiSceneSentence && (
                          <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-3 py-2 text-[11px] text-sky-200">
                            <strong className="text-sky-300">AI scene description:</strong> {geminiSceneSentence}
                          </div>
                        )}

                        <details open className="text-[11px] text-slate-400">
                          <summary className="cursor-pointer text-slate-300 hover:text-sky-300 select-none">
                            Per-rule evaluations (all rules A–E)
                          </summary>
                          <div className="mt-2 overflow-x-auto rounded-lg border border-slate-800 bg-[#0A1120]">
                            <table className="w-full text-left border-collapse text-[11px]">
                              <thead>
                                <tr className="border-b border-slate-800 text-slate-400 bg-[#080E1C]">
                                  <th className="py-2 px-3">Rule</th>
                                  <th className="py-2 px-3">Status</th>
                                  <th className="py-2 px-3">Required</th>
                                  <th className="py-2 px-3">Observed</th>
                                  <th className="py-2 px-3">Object</th>
                                  <th className="py-2 px-3">Time</th>
                                  <th className="py-2 px-3 text-right">SPS / ECS</th>
                                </tr>
                              </thead>
                              <tbody>
                                {(dr.rule_evaluations || []).map((re: any) => {
                                  const objShort = formatObjectIds(String(re.object_id || "none"), 3);
                                  const isUnchecked = re.status === "not checked" || re.sps === "-" || re.ecs === "-";
                                  const scoreText = isUnchecked
                                    ? "-"
                                    : `${Number(re.sps ?? 0).toFixed(2)} / ${Number(re.ecs ?? 0).toFixed(2)}`;
                                  return (
                                    <tr key={re.rule} className="border-b border-slate-800/50 last:border-b-0 hover:bg-slate-800/20">
                                      <td className="py-2 px-3 font-medium text-slate-200 whitespace-nowrap">
                                        {ruleLabel(re.rule)}
                                      </td>
                                      <td className="py-2 px-3 whitespace-nowrap">
                                        <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase ${
                                          re.status === "passed"
                                            ? "bg-rose-500/20 text-rose-300 border border-rose-500/30"
                                            : re.status === "not checked"
                                            ? "bg-amber-500/15 text-amber-300 border border-amber-500/30"
                                            : "bg-slate-800 text-slate-400"
                                        }`}>
                                          {re.status}
                                        </span>
                                      </td>
                                      <td className="py-2 px-3 text-slate-300 whitespace-nowrap">{re.required_value}</td>
                                      <td className="py-2 px-3 text-slate-200">{re.actual_value}</td>
                                      <td className="py-2 px-3 font-mono text-slate-300 whitespace-nowrap" title={objShort.full}>
                                        {objShort.short}
                                      </td>
                                      <td className="py-2 px-3 font-mono text-slate-300 whitespace-nowrap">{re.time}</td>
                                      <td className="py-2 px-3 font-mono text-slate-200 text-right whitespace-nowrap">{scoreText}</td>
                                    </tr>
                                  );
                                })}
                              </tbody>
                            </table>
                          </div>
                        </details>
                      </div>
                    );
                  })()}
                </div>

                {/* 3. DETECTED OBJECTS */}
                <div className="rounded-lg border border-slate-800 bg-[#0A1120] p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-emerald-300">
                      3. Detected Objects ({filteredTracks.length} / {actLog.length} Tracks)
                    </span>
                    <div className="flex items-center gap-2">
                      <select
                        value={objTypeFilter}
                        onChange={(e) => setObjTypeFilter(e.target.value)}
                        className="bg-[#060B16] border border-slate-700 rounded px-2 py-1 text-[11px]"
                      >
                        <option value="all">All Types</option>
                        {Array.from(new Set(actLog.map((r) => r.type))).map((tp) => (
                          <option key={tp} value={tp}>{tp}</option>
                        ))}
                      </select>
                      <input
                        type="text"
                        value={objSearch}
                        onChange={(e) => setObjSearch(e.target.value)}
                        placeholder="Filter by ID, colour, activity..."
                        className="bg-[#060B16] border border-slate-700 rounded px-2 py-1 text-[11px] w-48"
                      />
                    </div>
                  </div>
                  <div className="overflow-x-auto max-h-[300px] overflow-y-auto">
                    <table className="w-full text-left border-collapse text-[11px]">
                      <thead>
                        <tr className="border-b border-slate-800 text-slate-400">
                          <th className="py-1.5 pr-2">ID</th>
                          <th className="py-1.5 pr-2">Type</th>
                          <th className="py-1.5 pr-2">Colour</th>
                          <th className="py-1.5 pr-2">Activity</th>
                          <th className="py-1.5 pr-2">First Seen</th>
                          <th className="py-1.5 pr-2">Last Seen</th>
                          <th className="py-1.5 pr-2">Duration</th>
                          <th className="py-1.5">Confidence</th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredTracks.map((rec: any) => (
                          <tr key={rec.track_id} className="border-b border-slate-800/60 hover:bg-slate-900/40">
                            <td className="py-1.5 pr-2 font-mono text-sky-300">#{rec.track_id}</td>
                            <td className="py-1.5 pr-2 font-semibold text-slate-100">{rec.type}</td>
                            <td className="py-1.5 pr-2 text-slate-200">{rec.colour}</td>
                            <td className="py-1.5 pr-2 text-emerald-300">{rec.activity}</td>
                            <td className="py-1.5 pr-2 font-mono text-slate-300">{rec.first_seen}</td>
                            <td className="py-1.5 pr-2 font-mono text-slate-300">{rec.last_seen}</td>
                            <td className="py-1.5 pr-2 font-mono">{rec.duration}s</td>
                            <td className="py-1.5 font-mono">{rec.mean_confidence}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                {/* 4. FRAME INDEX */}
                <div className="rounded-lg border border-slate-800 bg-[#0A1120] p-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="space-y-0.5">
                      <span className="text-xs font-semibold text-amber-300">
                        4. Frame Index ({indexedFrames.length} Frames · {realResult.counts?.frame_images_saved ?? indexedFrames.filter((f: any) => f.image_saved !== false).length} images saved)
                      </span>
                      {realResult.counts?.frame_save_reasons && (
                        <div className="text-[10px] text-slate-400">
                          Saved for:{" "}
                          {Object.entries(realResult.counts.frame_save_reasons)
                            .map(([k, v]) => `${k} (${v})`)
                            .join(" · ")}
                        </div>
                      )}
                    </div>
                    <div className="flex items-center gap-2">
                      <label className="flex items-center gap-1 text-[11px] text-slate-300">
                        <input
                          type="checkbox"
                          checked={frameImportantOnly}
                          onChange={(e) => setFrameImportantOnly(e.target.checked)}
                        />
                        Saved images only
                      </label>
                      <input
                        type="text"
                        value={frameSearch}
                        onChange={(e) => {
                          setFrameSearch(e.target.value);
                          if (!e.target.value.trim()) setFtsResults(null);
                        }}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") void runFrameFtsSearch(frameSearch);
                        }}
                        placeholder='e.g. "white car", "person running", "truck 00:10-00:30"'
                        className="bg-[#060B16] border border-slate-700 rounded px-2 py-1 text-[11px] w-64"
                      />
                      <button
                        onClick={() => void runFrameFtsSearch(frameSearch)}
                        className="px-2.5 py-1 rounded bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-[11px]"
                      >
                        Search
                      </button>
                      {ftsResults && (
                        <button
                          onClick={() => { setFrameSearch(""); setFtsResults(null); }}
                          className="px-2 py-1 rounded border border-slate-700 bg-[#060B16] text-slate-300 text-[11px]"
                        >
                          Clear
                        </button>
                      )}
                    </div>
                  </div>
                  {ftsResults ? (
                    ftsResults.matches.length === 0 ? (
                      <div className="rounded bg-[#060B16] border border-slate-800 p-4 text-slate-400 text-xs">
                        {ftsResults.message}
                      </div>
                    ) : (
                      <div className="space-y-2">
                        <div className="text-[11px] text-emerald-300 font-mono">{ftsResults.message} — click any result to inspect frame</div>
                        <div className="grid sm:grid-cols-2 md:grid-cols-4 gap-3 max-h-[420px] overflow-y-auto">
                          {ftsResults.matches.map((m: any) => (
                            <button
                              key={m.frame_id}
                              onClick={() => {
                                setModalFrameId(m.frame_id);
                                setHighlightedTrackId(m.track_id ? String(m.track_id) : null);
                              }}
                              className="text-left rounded-lg bg-[#060B16] hover:border-sky-500/60 border border-emerald-500/40 overflow-hidden transition"
                            >
                              {m.thumbnail_url ? (
                                <img src={m.thumbnail_url} alt={m.frame_id} className="w-full h-28 object-cover bg-black" />
                              ) : (
                                <div className="w-full h-28 bg-slate-900 flex items-center justify-center text-[10px] text-slate-500">
                                  Detection metadata only
                                </div>
                              )}
                              <div className="p-2 space-y-1 text-[10px]">
                                <div className="flex justify-between font-mono text-sky-300">
                                  <span>{m.frame_id}</span>
                                  <span>{m.time}</span>
                                </div>
                                <div className="text-emerald-300 font-mono truncate">
                                  Matched: {(m.matched_words || []).join(", ")}
                                </div>
                                <div className="text-slate-300">{m.why_matched}</div>
                              </div>
                            </button>
                          ))}
                        </div>
                      </div>
                    )
                  ) : (
                  <div className="grid sm:grid-cols-2 md:grid-cols-4 gap-3 max-h-[420px] overflow-y-auto">
                    {indexedFrames.map((fr: any) => (
                      <button
                        key={fr.frame_id}
                        onClick={() => {
                          setModalFrameId(fr.frame_id);
                          setHighlightedTrackId(null);
                        }}
                        className="text-left rounded-lg bg-[#060B16] hover:border-sky-500/60 border border-slate-800 overflow-hidden transition"
                      >
                        {fr.thumbnail_url ? (
                          <img
                            src={fr.thumbnail_url}
                            alt={fr.frame_id}
                            className="w-full h-28 object-cover bg-black"
                          />
                        ) : (
                          <div className="w-full h-28 bg-slate-900 flex items-center justify-center text-[10px] text-slate-500">
                            {fr.object_count} detection(s)
                          </div>
                        )}
                        <div className="p-2 space-y-1 text-[10px]">
                          <div className="flex justify-between font-mono text-sky-300">
                            <span>{fr.frame_id}</span>
                            <span>{fr.time}</span>
                          </div>
                          <div className="text-slate-200 truncate">
                            {(fr.objects || []).map((o: any) => `${o.colour !== "unclear" ? o.colour + " " : ""}${o.type} #${o.track_id}`).join(", ") || "No tracked objects"}
                          </div>
                          <div className="text-amber-300/90 truncate">{fr.why_saved}</div>
                        </div>
                      </button>
                    ))}
                  </div>
                  )}
                </div>

                {/* LARGE FRAME VIEW MODAL */}
                {modalFrameId && (() => {
                  const allFrames: any[] = realResult.frame_index || [];
                  const curIdx = allFrames.findIndex((f: any) => f.frame_id === modalFrameId);
                  const fr = curIdx >= 0 ? allFrames[curIdx] : null;
                  if (!fr) return null;
                  const prevFr = curIdx > 0 ? allFrames[curIdx - 1] : null;
                  const nextFr = curIdx >= 0 && curIdx < allFrames.length - 1 ? allFrames[curIdx + 1] : null;
                  const frObjs: any[] = fr.objects || [];
                  const fw = Number(fr.frame_width || 1280);
                  const fh = Number(fr.frame_height || 720);
                  const typeCounts: Record<string, number> = {};
                  const actSet = new Set<string>();
                  frObjs.forEach((o: any) => {
                    typeCounts[o.type] = (typeCounts[o.type] || 0) + 1;
                    if (o.activity && o.activity !== "unknown" && o.activity !== "unclear") actSet.add(o.activity);
                  });
                  const objSummary = Object.entries(typeCounts).map(([k, v]) => `${v} ${k}${v > 1 ? "s" : ""}`).join(", ");
                  const sceneLines = [
                    `Frame ${fr.frame_id} captured at ${fr.time} (${fr.time_seconds}s) in ${realResult.location || "unknown location"}.`,
                    frObjs.length > 0
                      ? `Detected ${frObjs.length} tracked object(s): ${objSummary}.`
                      : "No tracked objects were detected in this sampled frame.",
                    actSet.size > 0
                      ? `Observed activities include ${Array.from(actSet).slice(0, 4).join(", ")}.`
                      : `Saved reason: ${fr.why_saved || "Sampled frame"}.`,
                  ];
                  return (
                    <div
                      className="fixed inset-0 z-50 bg-black/80 backdrop-blur-sm flex items-center justify-center p-4"
                      onClick={() => setModalFrameId(null)}
                    >
                      <div
                        className="w-full max-w-6xl max-h-[92vh] overflow-y-auto rounded-2xl border border-slate-700 bg-[#0A1120] p-5 space-y-4 shadow-2xl"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
                          <div className="flex items-center gap-3">
                            <span className="px-2.5 py-1 rounded bg-sky-500/20 text-sky-300 font-mono text-xs font-semibold">
                              {fr.frame_id}
                            </span>
                            <span className="font-mono text-xs text-slate-300">{fr.time} ({fr.time_seconds}s)</span>
                            <span className="text-[11px] text-amber-300/90">{fr.why_saved}</span>
                          </div>
                          <div className="flex items-center gap-2">
                            <button
                              disabled={!prevFr}
                              onClick={() => { if (prevFr) { setModalFrameId(prevFr.frame_id); setHighlightedTrackId(null); } }}
                              className="px-3 py-1 rounded border border-slate-700 bg-[#060B16] text-xs text-slate-200 disabled:opacity-40 hover:border-sky-500"
                            >
                              ← Previous
                            </button>
                            <button
                              disabled={!nextFr}
                              onClick={() => { if (nextFr) { setModalFrameId(nextFr.frame_id); setHighlightedTrackId(null); } }}
                              className="px-3 py-1 rounded border border-slate-700 bg-[#060B16] text-xs text-slate-200 disabled:opacity-40 hover:border-sky-500"
                            >
                              Next →
                            </button>
                            <button
                              onClick={() => {
                                jumpRealVideoTo(fr.time_seconds);
                                setModalFrameId(null);
                              }}
                              className="px-3 py-1 rounded bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold text-xs"
                            >
                              ▶ Play from here
                            </button>
                            <button
                              onClick={() => setModalFrameId(null)}
                              className="px-3 py-1 rounded border border-slate-700 bg-[#060B16] text-xs text-slate-300 hover:text-white"
                            >
                              Close ✕
                            </button>
                          </div>
                        </div>

                        <div className="grid lg:grid-cols-12 gap-4 items-start">
                          <div className="lg:col-span-7 space-y-3">
                            <div className="relative rounded-xl overflow-hidden border border-slate-800 bg-black">
                              {fr.thumbnail_url ? (
                                <img src={fr.thumbnail_url} alt={fr.frame_id} className="w-full h-auto block" />
                              ) : (
                                <div className="aspect-video flex items-center justify-center text-xs text-slate-400">
                                  Image not saved for this sampled frame (detection boxes shown below)
                                </div>
                              )}
                              <svg
                                viewBox={`0 0 ${fw} ${fh}`}
                                className="absolute inset-0 w-full h-full pointer-events-none"
                                preserveAspectRatio="none"
                              >
                                {frObjs.map((o: any) => {
                                  if (!Array.isArray(o.bbox) || o.bbox.length < 4) return null;
                                  const [x1, y1, x2, y2] = o.bbox;
                                  const isHl = highlightedTrackId === String(o.track_id);
                                  const strokeCol = isHl ? "#38bdf8" : "#22c55e";
                                  return (
                                    <g key={o.track_id}>
                                      <rect
                                        x={x1}
                                        y={y1}
                                        width={Math.max(4, x2 - x1)}
                                        height={Math.max(4, y2 - y1)}
                                        fill={isHl ? "rgba(56,189,248,0.18)" : "none"}
                                        stroke={strokeCol}
                                        strokeWidth={isHl ? 5 : 2}
                                      />
                                      <text
                                        x={x1 + 4}
                                        y={Math.max(18, y1 - 6)}
                                        fill={strokeCol}
                                        fontSize={isHl ? 22 : 16}
                                        fontWeight="bold"
                                      >
                                        {o.type} #{o.track_id}
                                      </text>
                                    </g>
                                  );
                                })}
                              </svg>
                            </div>
                            <div className="rounded-xl bg-[#060B16] border border-slate-800 p-3.5 text-xs text-slate-200 space-y-1">
                              <div className="text-[10px] uppercase tracking-wider text-sky-300 font-semibold">
                                Scene Summary
                              </div>
                              <p className="leading-relaxed">{sceneLines.join(" ")}</p>
                            </div>
                          </div>

                          <div className="lg:col-span-5 rounded-xl bg-[#060B16] border border-slate-800 p-3.5 space-y-2.5 max-h-[65vh] overflow-y-auto">
                            <div className="text-xs font-semibold text-slate-200">
                              Tracked Objects in Frame ({frObjs.length}) — click to highlight box
                            </div>
                            {frObjs.length === 0 ? (
                              <div className="text-xs text-slate-400">No objects tracked in this frame.</div>
                            ) : (
                              frObjs.map((o: any) => {
                                const rec = actByTidMap.get(String(o.track_id)) || {};
                                const isHl = highlightedTrackId === String(o.track_id);
                                const col = o.colour && o.colour !== "unclear" ? o.colour : "";
                                const desc = o.description && o.description !== "unclear" ? o.description : (rec.description && rec.description !== "unclear" ? rec.description : "");
                                const durVal = o.duration ?? rec.duration ?? 0;
                                return (
                                  <button
                                    key={o.track_id}
                                    onClick={() => setHighlightedTrackId(isHl ? null : String(o.track_id))}
                                    className={`w-full text-left rounded-lg border p-2.5 text-xs space-y-1 transition ${
                                      isHl
                                        ? "border-sky-400 bg-sky-950/30"
                                        : "border-slate-800 bg-[#0A1120] hover:border-slate-600"
                                    }`}
                                  >
                                    <div className="flex items-center justify-between gap-2">
                                      <span className="font-semibold text-slate-100">
                                        {col ? `${col} ` : ""}{o.type} <span className="font-mono text-sky-300">#{o.track_id}</span>
                                      </span>
                                      <span className="font-mono text-[10px] text-slate-400">{durVal}s</span>
                                    </div>
                                    <div className="text-[11px] text-emerald-300">Activity: {o.activity}</div>
                                    {desc && <div className="text-[11px] text-slate-300">{desc}</div>}
                                  </button>
                                );
                              })
                            )}
                          </div>
                        </div>
                      </div>
                    </div>
                  );
                })()}
              </div>
            );
          })()}
        </div>
      ) : mainTab === "alerts" ? (
        (() => {
          const actualAlerts: Array<Record<string, any>> = [
            ...(realResult?.key_moment_alerts || []).map((ka: any, i: number) => ({
              id: `KM-${i + 1}`,
              kind: "Key-Moment Behavioral Alert",
              rule: ka.rule,
              severity: ka.severity || "medium",
              status: ka.status || "confirmed",
              needs_review: Boolean(ka.needs_review),
              description: ka.description,
              reason: ka.reason,
              recommended_action: ka.recommended_action,
              frames: ka.frames || [],
              track_ids: ka.track_ids || [],
              location: realResult?.location || "unknown",
              score: null,
              score_parts: null,
            })),
            ...(realResult?.alerts || []).map((a: any) => ({
              id: a.alert_id,
              kind: "Track Security Score Alert",
              rule: `score >= ${a.threshold}`,
              severity: a.score >= 50 ? "high" : "medium",
              status: "confirmed",
              needs_review: false,
              description: `${String(a.object_class || "").toUpperCase()} Track #${a.track_id} (${a.first_seen_time} -> ${a.last_seen_time})`,
              reason: a.reason,
              recommended_action: "Inspect annotated video frames and verify track activity.",
              frames: [a.first_frame_id, a.last_frame_id].filter(Boolean),
              track_ids: [a.track_id],
              location: a.location || "unknown",
              score: a.score,
              score_parts: a.score_parts,
            })),
          ];
          const activeActual = actualAlerts[selectedRealAlertIdx] || actualAlerts[0] || null;

          return (
            <div className="flex-1 grid lg:grid-cols-12 gap-4 p-4 max-w-[1600px] w-full mx-auto">
              {/* Left 4 Cols: Actual Alerts Queue */}
              <div className="lg:col-span-4 rounded-xl border border-slate-800/90 bg-[#0A1120] p-4 flex flex-col gap-3 max-h-[calc(100vh-130px)] overflow-y-auto">
                <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100 flex items-center gap-2">
                      <AlertTriangle size={15} className="text-amber-400" /> Actual Alerts ({actualAlerts.length})
                    </h2>
                    <p className="text-[11px] text-slate-400 mt-0.5">
                      Real alerts from your uploaded video run only.
                    </p>
                  </div>
                </div>
                {actualAlerts.length === 0 ? (
                  <div className="rounded-lg bg-[#060B16] border border-slate-800 p-6 text-center text-slate-400 text-xs">
                    {realResult
                      ? "No alerts were raised for this uploaded video."
                      : "Upload a drone video first to see actual alerts here."}
                  </div>
                ) : (
                  actualAlerts.map((a, idx) => {
                    const isSelected = activeActual?.id === a.id && idx === selectedRealAlertIdx;
                    return (
                      <button
                        key={`${a.id}-${idx}`}
                        onClick={() => setSelectedRealAlertIdx(idx)}
                        className={`text-left rounded-xl border p-3.5 space-y-2 transition ${isSelected ? "border-sky-500/70 bg-sky-950/25 shadow-lg" : "border-slate-800 bg-[#060B16] hover:border-slate-700"}`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className={`px-2 py-0.5 rounded-full text-[10px] font-semibold uppercase ${a.severity === "high" ? "bg-red-500/20 text-red-300 border border-red-500/40" : "bg-amber-500/20 text-amber-300 border border-amber-500/40"}`}>
                            {a.severity}
                          </span>
                          <span className={`px-2 py-0.5 rounded font-mono text-[10px] ${a.needs_review ? "bg-rose-500/20 text-rose-300" : "bg-emerald-500/20 text-emerald-300"}`}>
                            {a.status}
                          </span>
                        </div>
                        <div className="text-xs text-slate-100 font-medium leading-relaxed">{a.description}</div>
                        <div className="flex items-center justify-between text-[10px] font-mono text-slate-400">
                          <span>{a.rule}</span>
                          <span>Frames: {a.frames.join(", ") || "—"}</span>
                        </div>
                      </button>
                    );
                  })
                )}
              </div>

              {/* Right 8 Cols: Actual Alert Detail Workspace */}
              <div className="lg:col-span-8 flex flex-col gap-4">
                {!activeActual ? (
                  <div className="flex-1 rounded-xl border border-slate-800 bg-[#0A1120] flex flex-col items-center justify-center text-slate-400 gap-2 py-16">
                    <Shield size={36} className="text-slate-600" />
                    <div className="text-sm">Select an alert from the left queue to inspect its frames, reason, and recommended action.</div>
                  </div>
                ) : (
                  <div className="rounded-xl border border-slate-800 bg-[#0A1120] p-5 space-y-4">
                    <div className="flex flex-wrap items-start justify-between gap-3">
                      <div className="space-y-1.5">
                        <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400 font-mono">
                          <span className="px-2 py-0.5 rounded bg-slate-800 text-sky-300">{activeActual.id}</span>
                          <span>{activeActual.kind}</span>
                          <span>·</span>
                          <span>Location: <strong className="text-slate-200">{activeActual.location}</strong></span>
                          {activeActual.score != null && (
                            <>
                              <span>·</span>
                              <span>Score: <strong className="text-rose-300">{activeActual.score}/100</strong></span>
                            </>
                          )}
                        </div>
                        <h2 className="text-base font-semibold text-white leading-snug">{activeActual.description}</h2>
                      </div>
                      <div className="flex items-center gap-2">
                        <span className={`px-2.5 py-1 rounded-full text-[11px] font-semibold uppercase ${activeActual.severity === "high" ? "bg-red-500/20 text-red-300 border border-red-500/40" : "bg-amber-500/20 text-amber-300 border border-amber-500/40"}`}>
                          {activeActual.severity} Priority
                        </span>
                        <span className={`px-2.5 py-1 rounded-full text-[11px] font-mono uppercase border ${activeActual.needs_review ? "bg-rose-500/20 text-rose-300 border-rose-500/40" : "bg-emerald-500/20 text-emerald-300 border-emerald-500/40"}`}>
                          {activeActual.status}
                        </span>
                      </div>
                    </div>

                    <div className="rounded-lg bg-[#060B16] border border-slate-800/90 p-3.5 space-y-1.5">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                        Reason ({activeActual.rule})
                      </div>
                      <div className="text-xs text-slate-200">{activeActual.reason}</div>
                    </div>

                    <div className="rounded-lg bg-amber-950/20 border border-amber-500/30 px-3.5 py-2.5 text-xs text-amber-200">
                      <strong className="text-amber-300 mr-1.5">Recommended Action:</strong>
                      {activeActual.recommended_action}
                    </div>

                    <div className="grid sm:grid-cols-2 gap-3 text-xs">
                      <div className="rounded-lg bg-[#060B16] border border-slate-800 p-3">
                        <div className="text-[10px] uppercase text-slate-400 mb-1">Frames</div>
                        <div className="font-mono text-sky-300">{activeActual.frames.join(", ") || "None"}</div>
                      </div>
                      <div className="rounded-lg bg-[#060B16] border border-slate-800 p-3">
                        <div className="text-[10px] uppercase text-slate-400 mb-1">Track IDs</div>
                        <div className="font-mono text-emerald-300">
                          {activeActual.track_ids.map((t: any) => `#${t}`).join(", ") || "None"}
                        </div>
                      </div>
                    </div>

                    {activeActual.score_parts && (
                      <div className="rounded-lg bg-[#060B16] border border-slate-800 p-3 text-xs">
                        <div className="text-[10px] uppercase text-slate-400 mb-2">Score Components</div>
                        <div className="grid grid-cols-4 gap-2 font-mono text-center">
                          <div className="p-2 rounded bg-[#0A1120] border border-slate-800">Zone: {activeActual.score_parts.restricted_zone}/0</div>
                          <div className="p-2 rounded bg-[#0A1120] border border-slate-800">Night: {activeActual.score_parts.night}/30</div>
                          <div className="p-2 rounded bg-[#0A1120] border border-slate-800">Stay: {activeActual.score_parts.long_stay}/20</div>
                          <div className="p-2 rounded bg-[#0A1120] border border-slate-800">Repeat: {activeActual.score_parts.repeat_visit}/10</div>
                        </div>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          );
        })()
      ) : null}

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
