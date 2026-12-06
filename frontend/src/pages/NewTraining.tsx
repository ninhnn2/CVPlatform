import { useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import { Alert, Box, Button, Checkbox, FormControlLabel, MenuItem, TextField, Typography } from "@mui/material";
import { Cols, Loading, Page, Panel } from "../components/common";
import { useApi } from "../hooks";
import { api } from "../services/api";
import type { Architecture, Dataset, Resources } from "../types";

const DEFAULTS = {
  experiment_name: "", description: "", architecture: "resnet18", pretrained: true, freeze_backbone: false,
  image_size: 224, normalize: true, horizontal_flip: true, rotation_deg: 0, random_crop: false, color_jitter: 0,
  epochs: 20, batch_size: 32, num_workers: 4, device: "auto", seed: 42,
  optimizer: "adamw", lr: 0.001, weight_decay: 0.0001, momentum: 0.9,
  scheduler: "cosine", step_size: 10, gamma: 0.1, milestones: "10,15", patience: 3, max_lr: 0.01,
  loss: "cross_entropy", label_smoothing: 0, focal_gamma: 2,
  amp: "off", grad_accum_steps: 1, early_stopping_patience: 0, checkpoint_every: 0, monitor: "val_accuracy",
  task: "classification",
};
const DETECTION = { architecture: "yolo26n", image_size: 640, batch_size: 16, epochs: 50, lr: 0.001, amp: "fp16", monitor: "val_map50_95", pretrained: true, freeze_backbone: false };
const CLASSIFICATION = { architecture: "resnet18", image_size: 224, batch_size: 32, epochs: 20, lr: 0.001, amp: "off", monitor: "val_accuracy" };
type Form = typeof DEFAULTS;

function toConfig(f: Form) {
  return {
    experiment_name: f.experiment_name.trim(), task: f.task,
    model: { architecture: f.architecture, pretrained: f.pretrained, freeze_backbone: f.freeze_backbone },
    data: { image_size: f.image_size, normalize: f.task === "detection" ? false : f.normalize,
      augment: { horizontal_flip: f.horizontal_flip, rotation_deg: f.rotation_deg, random_crop: f.task === "detection" ? false : f.random_crop, color_jitter: f.color_jitter } },
    optimizer: { name: f.optimizer, lr: f.lr, weight_decay: f.weight_decay, momentum: f.momentum },
    scheduler: { name: f.scheduler, step_size: f.step_size, gamma: f.gamma, patience: f.patience,
      milestones: f.scheduler === "multistep" ? f.milestones.split(",").map((s) => parseInt(s.trim(), 10)).filter((n) => !isNaN(n)) : [],
      max_lr: f.scheduler === "onecycle" ? f.max_lr : null },
    loss: f.task === "detection" ? {} : { name: f.loss, label_smoothing: f.loss === "cross_entropy" ? f.label_smoothing : 0, focal_gamma: f.focal_gamma },
    epochs: f.epochs, batch_size: f.batch_size, num_workers: f.num_workers, device: f.device, seed: f.seed, amp: f.amp,
    grad_accum_steps: f.task === "detection" ? 1 : f.grad_accum_steps, early_stopping_patience: f.early_stopping_patience,
    checkpoint_every: f.checkpoint_every, monitor: f.monitor,
  };
}

export default function NewTraining() {
  const [params] = useSearchParams();
  const navigate = useNavigate();
  const datasets = useApi<Dataset[]>("/api/datasets");
  const zooAll = useApi<{ models: Architecture[] }>("/api/models");
  const sys = useApi<Resources>("/api/system/resources");
  const [f, setF] = useState<Form>({ ...DEFAULTS, ...(params.get("task") === "detection" ? { ...DETECTION, task: "detection" } : {}),
    ...(params.get("model") ? { architecture: params.get("model")! } : {}) });
  const detection = f.task === "detection";
  const zoo = { ...zooAll, data: zooAll.data ? { models: zooAll.data.models.filter((m) => m.task === f.task) } : null };
  const setTask = (task: string) => { setF((p) => ({ ...p, ...(task === "detection" ? DETECTION : CLASSIFICATION), task })); setDatasetId(""); setVersionId(""); setOk(false); setErrors([]); };
  const [datasetId, setDatasetId] = useState("");
  const [versionId, setVersionId] = useState(params.get("version") ?? "");
  const detail = useApi<Dataset>(datasetId ? `/api/datasets/${datasetId}` : null);
  const [errors, setErrors] = useState<string[]>([]);
  const [ok, setOk] = useState(false);
  const [busy, setBusy] = useState(false);

  const usable = datasets.data?.filter((d) => d.status === "ready" && d.task === f.task && (!detection || d.format === "yolo")) ?? [];
  const arch = zoo.data?.models.find((m) => m.name === f.architecture);
  const hasGpu = sys.data?.gpu.available ?? false;

  useEffect(() => {  // arriving with ?version=… : find the dataset that owns it
    if (!versionId || datasetId || !datasets.data) return;
    (async () => {
      for (const d of datasets.data!) {
        const full = await api<Dataset>(`/api/datasets/${d.id}`);
        if (full.versions?.some((v) => v.id === versionId)) {
          if (full.task === "detection" && f.task !== "detection") setF((p) => ({ ...p, ...DETECTION, task: "detection" }));
          setDatasetId(d.id); return;
        }
      }
    })();
  }, [versionId, datasetId, datasets.data]);
  useEffect(() => {  // choosing a dataset selects its newest version
    const versions = detail.data?.versions;
    if (versions?.length && !versions.some((v) => v.id === versionId)) setVersionId(versions[versions.length - 1].id);
  }, [detail.data]);  // eslint-disable-line
  useEffect(() => {  // switching architecture adopts its defaults
    if (arch) setF((p) => ({ ...p, image_size: arch.default_image_size, pretrained: arch.pretrained_available && p.pretrained,
      freeze_backbone: arch.pretrained_available && p.freeze_backbone }));
  }, [arch?.name]);  // eslint-disable-line

  const set = (k: keyof Form) => (e: any) => {
    const t = e.target;
    const v = t.type === "checkbox" ? t.checked : t.type === "number" ? (t.value === "" ? "" : Number(t.value)) : t.value;
    setF((p) => ({ ...p, [k]: v })); setOk(false);
  };
  const num = (k: keyof Form, label: string, props: any = {}) => (
    <TextField label={label} type="number" value={f[k] as number} onChange={set(k)} slotProps={{ htmlInput: props }} />
  );
  const sel = (k: keyof Form, label: string, options: (string | [string, string])[]) => (
    <TextField select label={label} value={f[k] as string} onChange={set(k)}>
      {options.map((o) => (typeof o === "string" ? <MenuItem key={o} value={o}>{o}</MenuItem> : <MenuItem key={o[0]} value={o[0]}>{o[1]}</MenuItem>))}
    </TextField>
  );
  const chk = (k: keyof Form, label: string, disabled = false) => (
    <FormControlLabel control={<Checkbox checked={f[k] as boolean} onChange={set(k)} disabled={disabled} />} label={label} />
  );

  const send = async (start: boolean) => {
    setBusy(true); setOk(false);
    const local: string[] = [];
    if (!f.experiment_name.trim()) local.push("Experiment name is required");
    if (!versionId) local.push("Choose a dataset and version");
    if (local.length) { setErrors(local); setBusy(false); return; }
    const body = { dataset_version_id: versionId, description: f.description, config: toConfig(f) };
    try {
      if (start) {
        const job = await api<{ id: string }>("/api/training/start", { json: body });
        navigate(`/jobs/${job.id}`);
      } else {
        const res = await api<{ valid: boolean; errors: string[] }>("/api/training/validate", { json: body });
        setErrors(res.errors); setOk(res.valid);
      }
    } catch (e: any) { setErrors(e.errors?.length ? e.errors : [e.message]); } finally { setBusy(false); }
  };

  const version = detail.data?.versions?.find((v) => v.id === versionId);
  return (
    <Page title="New training experiment" subtitle="The full configuration is stored with the experiment so the run can be reproduced."
      actions={<>
        <Button variant="outlined" onClick={() => send(false)} disabled={busy}>Validate</Button>
        <Button variant="contained" onClick={() => send(true)} disabled={busy}>Start training</Button>
      </>}>
      <Loading error={datasets.error ?? zoo.error} loading={datasets.loading || zoo.loading}>
        <Box sx={{ display: "grid", gap: 2 }}>
          {usable.length === 0 && <Alert severity="warning">{detection ? "No ready YOLO-format detection dataset. Import one on the Datasets page, or export one from a label project (Auto Labeling)." : "No ready classification dataset. Add one on the Datasets page first."}</Alert>}
          {errors.length > 0 && <Alert severity="error"><b>Configuration problems</b><ul style={{ margin: "4px 0 0", paddingLeft: 18 }}>{errors.map((e) => <li key={e}>{e}</li>)}</ul></Alert>}
          {ok && <Alert severity="success">Configuration is valid.</Alert>}
          <Cols min={400}>
            <Panel title="Experiment">
              <Cols min={170} gap={1.5}>
                <TextField select label="Task" value={f.task} onChange={(e) => setTask(e.target.value)}>
                  <MenuItem value="classification">Image classification</MenuItem><MenuItem value="detection">Object detection</MenuItem>
                </TextField>
                <TextField label="Experiment name" value={f.experiment_name} onChange={set("experiment_name")} required />
                <TextField select label="Dataset" value={datasetId} onChange={(e) => { setDatasetId(e.target.value); setVersionId(""); }}>
                  {usable.map((d) => <MenuItem key={d.id} value={d.id}>{d.name} ({d.num_classes} classes)</MenuItem>)}
                </TextField>
                <TextField select label="Dataset version" value={detail.data?.versions?.some((v) => v.id === versionId) ? versionId : ""} onChange={(e) => setVersionId(e.target.value)} disabled={!detail.data}>
                  {detail.data?.versions?.map((v) => <MenuItem key={v.id} value={v.id}>v{v.version} · {v.counts.train}/{v.counts.val}/{v.counts.test}</MenuItem>)}
                </TextField>
              </Cols>
              <TextField label="Description" value={f.description} onChange={set("description")} fullWidth multiline minRows={2} sx={{ mt: 1.5 }} />
              {version && <Typography variant="caption" color="text.secondary">train {version.counts.train} · val {version.counts.val} · test {version.counts.test} images</Typography>}
            </Panel>
            <Panel title="Model">
              <Cols min={170} gap={1.5}>
                <TextField select label="Architecture" value={zoo.data?.models.some((m) => m.name === f.architecture) ? f.architecture : ""} onChange={set("architecture")}>
                  {zoo.data?.models.map((m) => <MenuItem key={m.name} value={m.name}>{m.display_name}</MenuItem>)}
                </TextField>
                {num("image_size", "Image size (px)", { min: arch?.min_image_size ?? 16, step: detection ? 32 : 16 })}
              </Cols>
              <Box sx={{ mt: 1 }}>
                {chk("pretrained", arch?.pretrained_available ? `Pretrained weights (${arch.pretrained_source})` : "Pretrained weights (not available)", !arch?.pretrained_available)}
                {chk("freeze_backbone", detection ? "Freeze backbone (first 10 layers)" : "Freeze backbone (train the head only)", !f.pretrained)}
                {detection && arch && <Typography variant="caption" color="text.secondary" sx={{ display: "block" }}>{arch.description} Training runs on Ultralytics; image size must be a multiple of 32.</Typography>}
              </Box>
            </Panel>
            <Panel title="Training">
              <Cols min={130} gap={1.5}>
                {num("epochs", "Epochs", { min: 1 })}
                {num("batch_size", "Batch size", { min: 1 })}
                {num("num_workers", "Data workers", { min: 0 })}
                {sel("device", "Device", [["auto", hasGpu ? "auto (CUDA)" : "auto (CPU)"], ["cuda", "CUDA"], ["cpu", "CPU"]])}
                {num("seed", "Random seed")}
                {sel("amp", "Mixed precision", detection ? [["off", "off (FP32)"], ["fp16", "FP16"]] : [["off", "off (FP32)"], ["fp16", "FP16"], ["bf16", "BF16"]])}
                {!detection && num("grad_accum_steps", "Grad accumulation", { min: 1 })}
                {num("early_stopping_patience", "Early stop patience", { min: 0 })}
                {num("checkpoint_every", "Checkpoint every N", { min: 0 })}
                {sel("monitor", "Best model by", detection ? [["val_map50_95", "val mAP50-95"], ["val_map50", "val mAP50"]] : [["val_accuracy", "val accuracy"], ["val_f1", "val F1"], ["val_loss", "val loss"]])}
              </Cols>
              <Typography variant="caption" color="text.secondary">Early stop patience 0 = off. The last and best checkpoints are always saved; "every N" adds numbered ones.</Typography>
            </Panel>
            <Panel title="Optimizer and schedule">
              <Cols min={130} gap={1.5}>
                {sel("optimizer", "Optimizer", [["sgd", "SGD"], ["adam", "Adam"], ["adamw", "AdamW"], ["rmsprop", "RMSprop"]])}
                {num("lr", "Learning rate", { step: 0.0001, min: 0 })}
                {num("weight_decay", "Weight decay", { step: 0.0001, min: 0 })}
                {(f.optimizer === "sgd" || f.optimizer === "rmsprop") && num("momentum", "Momentum", { step: 0.05, min: 0, max: 0.99 })}
                {sel("scheduler", "LR scheduler", detection ? [["cosine", "cosine"], ["none", "linear decay"]] : [["none", "none"], ["step", "StepLR"], ["multistep", "MultiStepLR"], ["cosine", "CosineAnnealingLR"], ["plateau", "ReduceLROnPlateau"], ["onecycle", "OneCycleLR"]])}
                {f.scheduler === "step" && num("step_size", "Step size (epochs)", { min: 1 })}
                {f.scheduler === "multistep" && <TextField label="Milestones (epochs)" value={f.milestones} onChange={set("milestones")} />}
                {["step", "multistep", "plateau"].includes(f.scheduler) && num("gamma", "Decay factor", { step: 0.05, min: 0.01, max: 1 })}
                {f.scheduler === "plateau" && num("patience", "Plateau patience", { min: 0 })}
                {f.scheduler === "onecycle" && num("max_lr", "Peak LR", { step: 0.001, min: 0 })}
              </Cols>
            </Panel>
            {!detection && <Panel title="Loss">
              <Cols min={150} gap={1.5}>
                {sel("loss", "Loss function", [["cross_entropy", "CrossEntropyLoss"], ["bce_with_logits", "BCEWithLogitsLoss"], ["focal", "Focal Loss"]])}
                {f.loss === "cross_entropy" && num("label_smoothing", "Label smoothing", { step: 0.05, min: 0, max: 0.9 })}
                {f.loss === "focal" && num("focal_gamma", "Focal gamma", { step: 0.5, min: 0 })}
              </Cols>
            </Panel>}
            <Panel title="Preprocessing and augmentation">
              <Cols min={150} gap={1.5}>
                {num("rotation_deg", "Random rotation (± deg)", { min: 0, max: 180 })}
                {num("color_jitter", "Color jitter (0–1)", { step: 0.05, min: 0, max: 1 })}
              </Cols>
              <Box sx={{ mt: 1 }}>
                {!detection && chk("normalize", "Normalize (ImageNet mean/std)")}
                {chk("horizontal_flip", "Random horizontal flip")}
                {!detection && chk("random_crop", "Random resized crop")}
                {detection && <Typography variant="caption" color="text.secondary" sx={{ display: "block" }}>Detection also uses Ultralytics' default mosaic, scale and HSV augmentation.</Typography>}
              </Box>
              <Typography variant="caption" color="text.secondary">Augmentation is applied in memory to the training split only; files on disk are never changed.</Typography>
            </Panel>
          </Cols>
        </Box>
      </Loading>
    </Page>
  );
}
