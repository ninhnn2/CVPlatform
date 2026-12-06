export type JobStatus = "queued" | "running" | "stopping" | "stopped" | "completed" | "failed";

export interface DatasetVersion {
  id: string; dataset_id: string; version: number; notes: string;
  split_config: { mode: string; ratios: Record<string, number> | null; seed: number | null; drop_duplicates: boolean };
  counts: Record<string, number>; created_at: string;
}
export interface Dataset {
  id: string; name: string; description: string; source_type: string; format: string | null; task: string | null;
  status: "processing" | "ready" | "invalid"; error: string | null; num_images: number; num_classes: number;
  num_versions: number; created_at: string; total_bytes: number | null; num_corrupt: number | null; num_duplicates: number | null;
  root_path?: string; classes?: string[]; versions?: DatasetVersion[];
  stats?: {
    class_counts: { class: string; count: number }[]; count_unit: string;
    width: { min: number; max: number; mean: number } | null; height: { min: number; max: number; mean: number } | null;
    extensions: Record<string, number>; predefined_splits: Record<string, number>; num_boxes?: number;
  };
  validation?: {
    num_corrupt: number; num_duplicates: number; warnings: string[];
    corrupt: { path: string; error: string }[]; duplicates: { path: string; duplicate_of: string }[];
  };
}
export interface ImageItem {
  path: string; label: number | null; split: string | null; width?: number; height?: number; ok: boolean;
  error?: string; duplicate_of?: string; num_boxes: number | null;
}
export interface Architecture {
  id: string; name: string; display_name: string; task: string; family: string; description: string;
  pretrained_available: boolean; pretrained_source: string | null; default_image_size: number; min_image_size: number; source: string;
}
export interface ModelStats {
  total_params: number; trainable_params: number; size_mb_fp32: number; flops: number | null; flops_error: string | null;
  input_shape: number[]; layers: { name: string; type: string; output_shape: number[] | null; params: number }[];
}
export interface EpochRecord {
  epoch: number; train_loss: number; train_accuracy: number; val_loss: number; val_accuracy: number;
  val_precision: number; val_recall: number; val_f1: number; lr: number; epoch_time_s: number; gpu_mem_mb?: number; is_best: boolean;
}
export interface Job {
  id: string; experiment_id: string; name: string; description: string; status: JobStatus; current_epoch: number;
  total_epochs: number; progress: number; error: string | null; architecture: string; architecture_display: string;
  dataset: string; dataset_id: string; dataset_version_id: string; best_metrics: Record<string, number>;
  duration_s: number; resume_count: number; created_at: string; started_at: string | null; finished_at: string | null;
  history?: EpochRecord[]; config?: any; environment?: Record<string, any>; mlflow_run_id?: string | null;
  output_dir?: string; classes?: string[]; split_counts?: Record<string, number>; job_id?: string;
}
export interface JobEvent {
  type: "start" | "progress" | "epoch" | "log" | "status" | "end"; ts: number; level?: string; message?: string;
  status?: JobStatus; epoch?: number; epochs?: number; step?: number; steps?: number; loss?: number; lr?: number;
}
export interface Gpu { index: number; name: string; utilization: number; memory_used_mb: number; memory_total_mb: number; temperature_c: number | null }
export interface Resources {
  cpu_percent: number; cpu_count: number; ram_used_mb: number; ram_total_mb: number; ram_percent: number;
  disk_used_gb: number; disk_total_gb: number; disk_percent: number;
  gpu: { available: boolean; gpus: Gpu[]; reason?: string };
}
export interface Evaluation {
  id: string; job_id: string; experiment_name: string; checkpoint: string; split: string; status: string; error: string | null;
  created_at: string; summary: Record<string, number | null>;
  metrics?: {
    accuracy: number; precision: number; recall: number; f1: number; num_samples: number; loss?: number;
    macro_auc: number | null; macro_ap: number | null; classes: string[]; confusion_matrix: number[][];
    per_class: { class: string; precision: number; recall: number; f1: number; support: number }[];
    roc_curves: { class: string; auc: number; fpr: number[]; tpr: number[] }[];
    pr_curves: { class: string; ap: number; recall: number[]; precision: number[] }[];
  };
}
export interface Artifact {
  id: string; model_id: string; format: string; status: string; options: Record<string, any>; filename: string | null;
  size_bytes: number | null; metadata: Record<string, any>; validation: Record<string, any>; error: string | null; created_at: string;
}
export interface RegisteredModel {
  id: string; name: string; version: number; description: string; stage: string; job_id: string; experiment_name: string;
  architecture: string; metrics: Record<string, number | string>; num_artifacts: number; created_at: string;
  metadata?: Record<string, any>; artifacts?: Artifact[];
}
export interface Summary {
  datasets: number; architectures: number; registered_models: number; experiments: number;
  jobs: Record<JobStatus, number>; recent: Job[];
}
