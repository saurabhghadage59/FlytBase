import React, { useEffect, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  MessageSquare,
  PlayCircle,
  Search,
  Shield,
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
  OverviewData,
  RunProgress,
  VideoFrame,
} from "./types";

type Tab = "overview" | "run" | "investigate" | "alerts" | "chat";

const STAGE_ORDER = [
  "ingest",
  "frames",
  "detection",
  "description",
  "memory",
  "scoring",
  "alert",
];

export default function App() {
  const [tab, setTab] = useState<Tab>("overview");
  const [dataset, setDataset] = useState<DatasetMode>("real");
  const [overview, setOverview] = useState<OverviewData | null>(null);
  const [frames, setFrames] = useState<VideoFrame[]>([]);
  const [alerts, setAlerts] = useState<AlertSummary[]>([]);
  const [selectedAlert, setSelectedAlert] = useState<AlertDetail | null>(null);
  const [selectedFrameId, setSelectedFrameId] = useState<string | null>(null);
  const [searchQ, setSearchQ] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Run page state
  const [samples, setSamples] = useState<Array<{ name: string; size_bytes: number }>>([]);
  const [chosenSample, setChosenSample] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [zone, setZone] = useState("parking");
  const [telemetryJson, setTelemetryJson] = useState('{"simulated": true, "altitude_m": 28}');
  const [activeRun, setActiveRun] = useState<RunProgress | null>(null);

  // Chat state
  const [chatInput, setChatInput] = useState("");
  const [chatLog, setChatLog] = useState<ChatResponse[]>([]);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  const loadData = async (ds: DatasetMode) => {
    setLoading(true);
    setError(null);
    try {
      const [ov, fr, al, sm] = await Promise.all([
        api.overview(ds),
        api.frames(ds),
        api.alerts(ds),
        api.samples(),
      ]);
      setOverview(ov);
      setFrames(fr);
      setAlerts(al);
      setSamples(sm);
      if (sm.length && !chosenSample) setChosenSample(sm[0].name);
      if (fr.length) setSelectedFrameId(fr[0].frame_id);
      if (al.length) {
        const d = await api.alertDetail(al[0].alert_id, ds);
        setSelectedAlert(d);
      } else {
        setSelectedAlert(null);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to load backend data.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData(dataset);
  }, [dataset]);

  useEffect(() => {
    if (!activeRun || activeRun.status !== "running") return;
    const id = window.setInterval(async () => {
      try {
        const p = await api.runProgress(activeRun.run_id);
        setActiveRun(p);
        if (p.status !== "running") loadData(dataset);
      } catch {
        window.clearInterval(id);
      }
    }, 1000);
    return () => window.clearInterval(id);
  }, [activeRun, dataset]);

  const handleStartRun = async () => {
    setError(null);
    try {
      let sourceKind: "sample" | "uploaded" = "sample";
      let sourceName = chosenSample;
      if (uploadFile) {
        const up = await api.uploadVideo(uploadFile, telemetryJson);
        sourceKind = "uploaded";
        sourceName = up.upload_name;
      }
      const started = await api.startRun(
        { source_kind: sourceKind, source_name: sourceName, zone },
        dataset
      );
      setActiveRun(await api.runProgress(started.run_id));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Failed to start pipeline run.");
    }
  };

  const handleAsk = async () => {
    if (!chatInput.trim()) return;
    try {
      const res = await api.chat(chatInput.trim(), dataset);
      setChatLog((prev) => [...prev, res]);
      setChatInput("");
    } catch (e) {
      setError(e instanceof Error ? e.message : "Chat request failed.");
    }
  };

  const jumpToFrame = (fid: string) => {
    setSelectedFrameId(fid);
    setTab("investigate");
    const target = frames.find((f) => f.frame_id === fid);
    if (videoRef.current && target?.source_timestamp_ms != null) {
      videoRef.current.currentTime = target.source_timestamp_ms / 1000;
    }
  };

  const selectedFrame = frames.find((f) => f.frame_id === selectedFrameId) || null;
  const filteredFrames = frames.filter((f) => {
    if (!searchQ.trim()) return true;
    const q = searchQ.toLowerCase();
    return (
      f.frame_id.toLowerCase().includes(q) ||
      (f.description || "").toLowerCase().includes(q) ||
      (f.activity || "").toLowerCase().includes(q)
    );
  });

  const navItems: Array<{ id: Tab; label: string; icon: React.ReactNode }> = [
    { id: "overview", label: "Overview", icon: <Activity size={16} /> },
    { id: "run", label: "Run Pipeline", icon: <PlayCircle size={16} /> },
    { id: "investigate", label: "Investigate", icon: <Search size={16} /> },
    { id: "alerts", label: "Why This Alert?", icon: <AlertTriangle size={16} /> },
    { id: "chat", label: "Ask Sentinel", icon: <MessageSquare size={16} /> },
  ];

  const sevChartData = overview
    ? Object.entries(overview.alerts_by_severity).map(([name, count]) => ({ name, count }))
    : [];
  const timelineData = overview
    ? overview.timeline_frames.map((f) => ({
        t: `${Math.round((f.source_timestamp_ms || 0) / 1000)}s`,
        detections: f.detection_count || 0,
      }))
    : [];

  return (
    <div className="flex min-h-screen bg-soc-bg text-slate-100">
      <aside className="w-60 border-r border-soc-border bg-soc-sidebar p-4 flex flex-col gap-4">
        <div className="flex items-center gap-2 text-sky-400 font-bold text-lg">
          <Shield size={20} /> SENTINEL
        </div>
        <select
          value={dataset}
          onChange={(e) => setDataset(e.target.value as DatasetMode)}
          className="bg-soc-surface border border-soc-border rounded px-2 py-1.5 text-sm"
        >
          <option value="real">Real Video (YOLO11n)</option>
          <option value="synthetic">Synthetic Regression</option>
        </select>
        <nav className="flex flex-col gap-1">
          {navItems.map((item) => (
            <button
              key={item.id}
              onClick={() => setTab(item.id)}
              className={`flex items-center gap-2 px-3 py-2 rounded text-sm text-left ${
                tab === item.id
                  ? "bg-sky-500/20 text-sky-300 border border-sky-500/30"
                  : "text-slate-300 hover:bg-soc-surface"
              }`}
            >
              {item.icon} {item.label}
            </button>
          ))}
        </nav>
        <div className="mt-auto text-xs text-slate-500">
          Telemetry is explicitly labelled as simulated when no flight log exists.
        </div>
      </aside>

      <main className="flex-1 p-6 overflow-y-auto">
        {error && (
          <div className="mb-4 rounded border border-red-500/40 bg-red-950/50 px-4 py-2 text-sm text-red-200">
            {error}
          </div>
        )}
        {loading && <div className="text-sm text-slate-400 mb-3">Loading from FastAPI…</div>}

        {tab === "overview" && overview && (
          <div className="space-y-5">
            <h1 className="text-xl font-bold">Security Overview</h1>
            <div className="rounded border border-sky-500/30 bg-soc-surface p-4 text-sm text-slate-200">
              {overview.summary}
            </div>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
              {[
                ["Frames", overview.kpis.total_frames],
                ["Events", overview.kpis.total_events],
                ["Alerts", overview.kpis.total_alerts],
                ["High Alerts", overview.kpis.high_severity_alerts],
              ].map(([k, v]) => (
                <div key={String(k)} className="rounded border border-soc-border bg-soc-surface p-4">
                  <div className="text-xs uppercase tracking-wider text-slate-400">{k}</div>
                  <div className="text-2xl font-bold mt-1">{v}</div>
                </div>
              ))}
            </div>
            <div className="grid md:grid-cols-2 gap-4">
              <div className="rounded border border-soc-border bg-soc-surface p-4 h-64">
                <div className="text-sm font-semibold mb-2">Alerts by Severity</div>
                {sevChartData.length ? (
                  <ResponsiveContainer width="100%" height="88%">
                    <BarChart data={sevChartData}>
                      <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                      <XAxis dataKey="name" stroke="#94A3B8" fontSize={11} />
                      <YAxis stroke="#94A3B8" fontSize={11} />
                      <Tooltip />
                      <Bar dataKey="count" fill="#F97316" />
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="text-sm text-slate-400 pt-10">No alerts raised under existing rules.</div>
                )}
              </div>
              <div className="rounded border border-soc-border bg-soc-surface p-4 h-64">
                <div className="text-sm font-semibold mb-2">Detection Timeline</div>
                {timelineData.length ? (
                  <ResponsiveContainer width="100%" height="88%">
                    <LineChart data={timelineData}>
                      <CartesianGrid stroke="#1E293B" strokeDasharray="3 3" />
                      <XAxis dataKey="t" stroke="#94A3B8" fontSize={11} />
                      <YAxis stroke="#94A3B8" fontSize={11} />
                      <Tooltip />
                      <Line type="monotone" dataKey="detections" stroke="#22C55E" strokeWidth={2} />
                    </LineChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="text-sm text-slate-400 pt-10">No real-video timeline in this dataset.</div>
                )}
              </div>
            </div>
          </div>
        )}

        {tab === "run" && (
          <div className="space-y-4 max-w-2xl">
            <h1 className="text-xl font-bold">Run Pipeline</h1>
            <div className="rounded border border-soc-border bg-soc-surface p-4 space-y-3">
              <div>
                <label className="text-xs text-slate-400 block mb-1">Preloaded Sample Clip</label>
                <select
                  value={chosenSample}
                  onChange={(e) => setChosenSample(e.target.value)}
                  className="w-full bg-soc-bg border border-soc-border rounded px-2 py-1.5 text-sm"
                >
                  {samples.map((s) => (
                    <option key={s.name} value={s.name}>
                      {s.name} ({(s.size_bytes / 1024 / 1024).toFixed(2)} MB)
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="text-xs text-slate-400 block mb-1">Or Upload MP4/AVI/MOV</label>
                <input
                  type="file"
                  accept=".mp4,.avi,.mov,.mkv"
                  onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
                  className="text-sm"
                />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <label className="text-xs text-slate-400 block mb-1">Zone (Simulated Telemetry)</label>
                  <select
                    value={zone}
                    onChange={(e) => setZone(e.target.value)}
                    className="w-full bg-soc-bg border border-soc-border rounded px-2 py-1.5 text-sm"
                  >
                    {["main_gate", "parking", "warehouse", "restricted_gate", "perimeter", "control_room_exterior"].map((z) => (
                      <option key={z} value={z}>{z}</option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="text-xs text-slate-400 block mb-1">Telemetry JSON (Simulated)</label>
                  <input
                    value={telemetryJson}
                    onChange={(e) => setTelemetryJson(e.target.value)}
                    className="w-full bg-soc-bg border border-soc-border rounded px-2 py-1.5 text-xs font-mono"
                  />
                </div>
              </div>
              <button
                onClick={handleStartRun}
                className="px-4 py-2 rounded bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-sm"
              >
                Start Pipeline Run
              </button>
            </div>
            {activeRun && (
              <div className="rounded border border-soc-border bg-soc-surface p-4 space-y-2">
                <div className="text-sm font-semibold">
                  Run {activeRun.run_id} — <span className="uppercase">{activeRun.status}</span>
                </div>
                {STAGE_ORDER.map((st) => {
                  const s = activeRun.stages[st];
                  return (
                    <div key={st} className="flex justify-between text-xs border-b border-soc-border py-1">
                      <span className="uppercase font-mono">{st}</span>
                      <span className="text-slate-300">{s?.status} {s?.detail ? `· ${s.detail}` : ""}</span>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        {tab === "investigate" && (
          <div className="space-y-4">
            <h1 className="text-xl font-bold">Investigate Frames & Video</h1>
            <input
              value={searchQ}
              onChange={(e) => setSearchQ(e.target.value)}
              placeholder="Search frame ID, activity, or description..."
              className="w-full max-w-md bg-soc-surface border border-soc-border rounded px-3 py-1.5 text-sm"
            />
            {selectedFrame?.video_id && (
              <video
                ref={videoRef}
                controls
                src={`/api/videos/${selectedFrame.video_id}/stream?dataset=${dataset}`}
                className="w-full max-w-xl rounded border border-soc-border"
              />
            )}
            {selectedFrame && dataset === "real" && selectedFrame.video_id && (
              <div className="grid md:grid-cols-2 gap-4">
                <img
                  src={`/api/frames/${selectedFrame.frame_id}/image/original?dataset=${dataset}`}
                  alt="Original"
                  className="rounded border border-soc-border w-full"
                />
                <img
                  src={`/api/frames/${selectedFrame.frame_id}/image/annotated?dataset=${dataset}`}
                  alt="Annotated"
                  className="rounded border border-soc-border w-full"
                />
              </div>
            )}
            <div className="rounded border border-soc-border bg-soc-surface overflow-x-auto">
              <table className="w-full text-xs text-left">
                <thead className="bg-slate-900/70 text-slate-400">
                  <tr>
                    <th className="p-2">Frame ID</th>
                    <th className="p-2">Time</th>
                    <th className="p-2">Zone</th>
                    <th className="p-2">Activity / Detections</th>
                    <th className="p-2">Event</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredFrames.slice(0, 40).map((f) => (
                    <tr
                      key={f.frame_id}
                      onClick={() => jumpToFrame(f.frame_id)}
                      className="border-t border-soc-border hover:bg-slate-800/40 cursor-pointer"
                    >
                      <td className="p-2 font-mono text-sky-400">{f.frame_id}</td>
                      <td className="p-2">{f.source_timestamp_ms != null ? `${(f.source_timestamp_ms / 1000).toFixed(1)}s` : f.timestamp}</td>
                      <td className="p-2">{f.zone || "—"}</td>
                      <td className="p-2">{f.detections ? f.detections.map((d) => `${d.class_name} ${(d.confidence * 100).toFixed(0)}%`).join(", ") || "clear" : f.activity}</td>
                      <td className="p-2 font-mono">{f.event_id || "—"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === "alerts" && (
          <div className="space-y-4">
            <h1 className="text-xl font-bold">Why This Alert?</h1>
            {!alerts.length ? (
              <div className="rounded border border-soc-border bg-soc-surface p-6 text-sm text-slate-400">
                No alerts raised under existing deterministic rules for this dataset.
                Switch to Synthetic Regression to inspect SPS/ECS alert breakdowns.
              </div>
            ) : (
              <div className="space-y-4">
                <select
                  value={selectedAlert?.alert_id || ""}
                  onChange={async (e) => setSelectedAlert(await api.alertDetail(e.target.value, dataset))}
                  className="bg-soc-surface border border-soc-border rounded px-3 py-1.5 text-sm"
                >
                  {alerts.map((a) => (
                    <option key={a.alert_id} value={a.alert_id}>
                      {a.alert_id} · {a.severity.toUpperCase()} · SPS={a.sps} · ECS={a.ecs}
                    </option>
                  ))}
                </select>
                {selectedAlert && (
                  <div className="space-y-4">
                    <div className="rounded border border-soc-border bg-soc-surface p-4 text-sm space-y-1">
                      <div className="font-semibold text-base">{selectedAlert.title}</div>
                      <div>Rule fired: <code className="text-sky-300">{selectedAlert.rule_id}</code></div>
                      <div>Rationale: {selectedAlert.rationale}</div>
                      <div className="text-amber-300">Recommended action: {selectedAlert.recommended_action}</div>
                    </div>
                    <div className="grid md:grid-cols-2 gap-4">
                      <div className="rounded border border-soc-border bg-soc-surface p-4">
                        <div className="text-sm font-semibold mb-2">SPS Terms (value × weight = contribution)</div>
                        <table className="w-full text-xs">
                          <tbody>
                            {selectedAlert.sps_terms.map((t) => (
                              <tr key={t.term} className="border-t border-soc-border">
                                <td className="py-1">{t.term}</td>
                                <td className="py-1 font-mono text-right">{t.value} × {t.weight} = <strong>{t.contribution}</strong></td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                      <div className="rounded border border-soc-border bg-soc-surface p-4">
                        <div className="text-sm font-semibold mb-2">ECS Terms (value × weight = contribution)</div>
                        <table className="w-full text-xs">
                          <tbody>
                            {selectedAlert.ecs_terms.map((t) => (
                              <tr key={t.term} className="border-t border-soc-border">
                                <td className="py-1">{t.term}</td>
                                <td className="py-1 font-mono text-right">{t.value} × {t.weight} = <strong>{t.contribution}</strong></td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                    <div className="rounded border border-soc-border bg-soc-surface p-4 text-xs">
                      <div className="font-semibold mb-1">Evidence Frames</div>
                      <div className="flex flex-wrap gap-2">
                        {selectedAlert.evidence_frame_ids.map((fid) => (
                          <button
                            key={fid}
                            onClick={() => jumpToFrame(fid)}
                            className="px-2 py-1 rounded bg-sky-500/20 text-sky-300 font-mono"
                          >
                            {fid}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>
        )}

        {tab === "chat" && (
          <div className="space-y-4 max-w-3xl">
            <h1 className="text-xl font-bold">Ask Sentinel</h1>
            <div className="flex gap-2">
              <input
                value={chatInput}
                onChange={(e) => setChatInput(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && handleAsk()}
                placeholder="Ask e.g. 'Show person detections' or 'Any alerts?'"
                className="flex-1 bg-soc-surface border border-soc-border rounded px-3 py-2 text-sm"
              />
              <button
                onClick={handleAsk}
                className="px-4 py-2 rounded bg-sky-500 text-slate-950 font-semibold text-sm"
              >
                Ask
              </button>
            </div>
            <div className="space-y-3">
              {chatLog.map((c, idx) => (
                <div key={idx} className="rounded border border-soc-border bg-soc-surface p-4 text-sm space-y-2">
                  <div className="text-xs text-slate-400">Q: {c.question}</div>
                  <div>{c.answer}</div>
                  {c.cited_frame_ids.length > 0 && (
                    <div className="flex flex-wrap gap-1.5">
                      {c.cited_frame_ids.map((fid) => (
                        <button
                          key={fid}
                          onClick={() => jumpToFrame(fid)}
                          className="px-2 py-0.5 rounded bg-sky-500/20 text-sky-300 text-xs font-mono"
                        >
                          {fid}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ))}
              {!chatLog.length && (
                <div className="text-sm text-slate-400">
                  Read-only analyst chat. Click any cited Frame ID to jump to Investigate.
                </div>
              )}
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
