export type MediaType = "image";
export type JobStatus = "queued" | "running" | "done" | "failed";

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface DetectionItem {
  class_name: string;
  conf: number;
  bbox: BoundingBox;
  track_id?: number | null;
}

export interface JobAssetMap {
  original: string | null;
  enhanced: string | null;
  annotated: string | null;
}

export interface JobSummary {
  total_frames?: number | null;
  processed_frames?: number | null;
  detections_by_class: Record<string, number>;
}

export interface JobMetadata {
  media_type: MediaType;
  filename: string;
  content_type: string;
  warnings: string[];
  summary: JobSummary;
  image_detections: DetectionItem[];
}

export interface JobResponse {
  id: string;
  status: JobStatus;
  media_type: MediaType;
  filename: string;
  progress: number;
  step: string;
  error: string | null;
  created_at: string;
  updated_at: string;
  assets: JobAssetMap;
  metadata: JobMetadata | null;
}
