import type {
  AlertDetail,
  AlertSummary,
  ChatResponse,
  DatasetMode,
  OverviewData,
  RunProgress,
  VideoFrame,
} from "./types";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.text();
    throw new Error(body || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  overview: (dataset: DatasetMode) =>
    jsonFetch<OverviewData>(`/api/overview?dataset=${dataset}`),
  samples: () =>
    jsonFetch<Array<{ name: string; size_bytes: number; format: string }>>("/api/samples"),
  uploadVideo: async (file: File, telemetryJson?: string) => {
    const fd = new FormData();
    fd.append("file", file);
    if (telemetryJson) fd.append("telemetry_json", telemetryJson);
    return jsonFetch<{ upload_name: string; metadata: Record<string, unknown> }>(
      "/api/videos/upload",
      { method: "POST", body: fd }
    );
  },
  startRun: (payload: Record<string, unknown>, dataset: DatasetMode) =>
    jsonFetch<{ run_id: string; status: string }>(`/api/runs/start?dataset=${dataset}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  runProgress: (runId: string) =>
    jsonFetch<RunProgress>(`/api/runs/${encodeURIComponent(runId)}/progress`),
  frames: (dataset: DatasetMode, q?: string) =>
    jsonFetch<VideoFrame[]>(
      `/api/frames?dataset=${dataset}${q ? `&q=${encodeURIComponent(q)}` : ""}`
    ),
  alerts: (dataset: DatasetMode) =>
    jsonFetch<AlertSummary[]>(`/api/alerts?dataset=${dataset}`),
  alertDetail: (alertId: string, dataset: DatasetMode) =>
    jsonFetch<AlertDetail>(`/api/alerts/${encodeURIComponent(alertId)}?dataset=${dataset}`),
  chat: (question: string, dataset: DatasetMode) =>
    jsonFetch<ChatResponse>(`/api/chat?dataset=${dataset}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    }),
};
