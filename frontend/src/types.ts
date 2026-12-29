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
  status: string;
  zone: string;
  sps: number;
  ecs: number;
  title: string;
  rationale: string;
  recommended_action: string;
  triggered_rules?: string[];
  dwell_time_seconds?: number;
  evidence_frame_ids?: string[];
}

export interface ScoreTerm {
  term: string;
  value: number;
  weight: number;
  contribution: number;
}

export interface OperatorAction {
  action_id: number;
  alert_id: string;
  action_status: string;
  operator_note: string;
  acted_at: string;
}

export interface AlertDetail extends AlertSummary {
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
  operator_actions: OperatorAction[];
  evidence_timeline: Array<{
    frame_id: string;
    timestamp: string;
    zone: string;
    object_category: string | null;
    activity: string;
    description: string;
    telemetry_id: string | null;
  }>;
  two_dimensional_interpretation?: string;
  rule_reasons?: Record<string, string>;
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
  image_width?: number;
  image_height?: number;
  track_id?: number | null;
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

export interface ObservationRow {
  observation_id: string;
  frame_id: string;
  timestamp: string;
  zone: string;
  object_category: string | null;
  activity: string;
  detector_confidence: number | null;
  telemetry_status: string;
  quality: string;
  description?: string;
  event_id?: string | null;
  sps?: number | null;
  ecs?: number | null;
  severity_band?: string | null;
  track_id?: number | null;
  class_name?: string | null;
  detection_id?: string | null;
}

export interface LiveStreamMessage {
  type: "frame" | "vlm_update" | "completed" | "error" | "state";
  run_id?: string;
  frame_index?: number;
  total_frames?: number;
  frame_id?: string;
  video_id?: string;
  source_timestamp_ms?: number;
  original_url?: string;
  annotated_url?: string;
  detections?: DetectionItem[];
  simulated_telemetry?: {
    timestamp: string;
    zone: string;
    x: number;
    y: number;
    altitude: number;
    simulated: boolean;
    label: string;
  };
  observation?: {
    observation_id: string;
    zone: string;
    object_category: string | null;
    activity: string;
    description: string;
  };
  event?: {
    event_id: string;
    status: string;
    sps: number | null;
    ecs: number | null;
    severity_band: string | null;
  } | null;
  vlm?: {
    colour: string | null;
    vehicle_type: string | null;
    activity: string;
    one_line_observation: string;
    source: string;
    notes: string;
  };
  error?: string;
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
