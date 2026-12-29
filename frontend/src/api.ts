import type {
  AlertDetail,
  AlertSummary,
  ChatResponse,
  DatasetMode,
  ObservationRow,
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
  zones: () =>
    jsonFetch<
      Array<{
        zone_id: string;
        display_name: string;
        sensitivity: number;
        is_restricted: boolean;
        polygon: number[][];
      }>
    >("/api/zones"),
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
  frames: (dataset: DatasetMode, runId?: string | null, q?: string) =>
    jsonFetch<VideoFrame[]>(
      `/api/frames?dataset=${dataset}${runId ? `&run_id=${encodeURIComponent(runId)}` : ""}${q ? `&q=${encodeURIComponent(q)}` : ""}`
    ),
  observations: (dataset: DatasetMode, runId?: string | null) =>
    jsonFetch<ObservationRow[]>(
      `/api/observations?dataset=${dataset}${runId ? `&run_id=${encodeURIComponent(runId)}` : ""}`
    ),
  alerts: (dataset: DatasetMode) =>
    jsonFetch<AlertSummary[]>(`/api/alerts?dataset=${dataset}`),
  alertDetail: (alertId: string, dataset: DatasetMode) =>
    jsonFetch<AlertDetail>(`/api/alerts/${encodeURIComponent(alertId)}?dataset=${dataset}`),
  alertAction: (
    alertId: string,
    action: "acknowledged" | "escalated" | "dismissed",
    note: string,
    dataset: DatasetMode
  ) =>
    jsonFetch<{ alert_id: string; status: string; acted_at: string }>(
      `/api/alerts/${encodeURIComponent(alertId)}/action?dataset=${dataset}`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, note }),
      }
    ),
  chat: (question: string, dataset: DatasetMode) =>
    jsonFetch<ChatResponse>(`/api/chat?dataset=${dataset}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    }),
};
