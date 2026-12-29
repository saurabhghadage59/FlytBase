export type DatasetMode = "real" | "synthetic";

export interface OverviewData {
  dataset: string;
  summary: string;
  kpis: Record<string, number>;
  video_kpis: {
    has_video_data: boolean;
    videos_processed: number;
    frames_extracted: number;
    frames_processed: number;
    detection_instances: number;
    class_counts: Record<string, number>;
  };
  alerts_by_severity: Record<string, number>;
  events_by_band: Record<string, number>;
  recent_alerts: AlertSummary[];
  timeline_frames: VideoFrame[];
}

export interface AlertSummary {
  alert_id: string;
  event_id: string;
  rule_id: string;
  severity: string;
  zone: string;
  sps: number;
  ecs: number;
  title: string;
  rationale: string;
  recommended_action: string;
}

export interface ScoreTerm {
  term: string;
  value: number;
  weight: number;
  contribution: number;
}

export interface AlertDetail extends AlertSummary {
  status: string;
  band: string;
  object_category: string | null;
  activity_summary: string;
  first_seen: string;
  last_seen: string;
  evidence_frame_ids: string[];
  sps_terms: ScoreTerm[];
  ecs_terms: ScoreTerm[];
  thresholds: Record<string, number>;
  merge_history: Array<{ observation_id: string; decision: string; rationale: string }>;
  verify_result: {
    before_sps: number;
    before_ecs: number;
    after_sps: number;
    after_ecs: number;
    extra_frames_sampled: number;
    extra_detections_found: number;
    final_outcome: string;
    rationale: string;
  } | null;
}

export interface DetectionItem {
  detection_id: string;
  class_name: string;
  confidence: number;
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
}

export interface VideoFrame {
  frame_id: string;
  video_id?: string;
  source_timestamp_ms?: number;
  timestamp?: string;
  zone?: string;
  object_category?: string | null;
  activity?: string;
  description?: string;
  telemetry_status?: string;
  event_id?: string | null;
  detection_count?: number;
  detections?: DetectionItem[];
}

export interface RunProgress {
  run_id: string;
  source_name: string;
  status: string;
  error: string | null;
  stages: Record<string, { status: string; detail: string }>;
}

export interface ChatResponse {
  question: string;
  answer: string;
  cited_frame_ids: string[];
  cited_event_ids: string[];
  cited_alert_ids: string[];
  data_available: boolean;
}
