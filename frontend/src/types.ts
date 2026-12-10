/** Matches the backend's pipeline.MIN_FRAMES. */
export const MIN_FRAMES = 3;

export interface Frame {
  name: string;
  url: string;
  warnings: string[];
  included: boolean;
}

export interface Capture {
  id: string;
  name: string;
  class_name: string;
  status: "PROCESSING" | "READY" | "FAILED";
  width: number | null;
  height: number | null;
  duration_seconds: number | null;
  error_message: string | null;
  frames: Frame[];
}

export interface Reconstruction {
  id: string;
  capture_id: string | null;
  status: "QUEUED" | "PROCESSING" | "READY" | "FAILED";
  stage: "POSE_ESTIMATION" | "SPLATTING" | "ISOLATION";
  progress: number;
  review: "PENDING" | "ACCEPTED" | "REJECTED";
  created_at: string;
  input_frames: number;
  registered_frames: number;
  gaussian_count: number | null;
  processing_seconds: number;
  warnings: string[];
  error_message: string | null;
  /** The isolated object, in the object frame (origin at its centre, radius 1, up is -y). */
  model_url: string | null;
  scene_url: string | null;
}

/** Distances are in object radii, angles in degrees. */
export interface DatasetConfig {
  count: number;
  width: number;
  height: number;
  fov_degrees: number;
  distance_min: number;
  distance_max: number;
  elevation_min: number;
  elevation_max: number;
  brightness_min: number;
  brightness_max: number;
  /** Empty means random. */
  backgrounds: string[];
  seed: number;
}

export interface PlannedView {
  id: string;
  position: [number, number, number];
  rotation_wxyz: [number, number, number, number];
  focal_pixels: number;
  width: number;
  height: number;
  azimuth_degrees: number;
  elevation_degrees: number;
  distance: number;
  brightness: number;
  background: string;
}

export interface LabelledView {
  id: string;
  image_url: string;
  mask_url: string | null;
  bbox: [number, number, number, number] | null;
  width: number;
  height: number;
  flags: ("truncated" | "object_not_visible")[];
}

export interface Dataset {
  run_id: string;
  class_label: string;
  config: DatasetConfig;
  planned: PlannedView[];
  views: LabelledView[];
}
