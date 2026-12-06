import { useEffect, useMemo, useRef, useState } from "react";
import { Link as RouterLink, useNavigate, useParams, useSearchParams } from "react-router-dom";
import { Diagnostics } from "./Debugger";
import { Alert, Box, Button, Chip, Dialog, DialogActions, DialogContent, DialogTitle, LinearProgress, TextField, Typography } from "@mui/material";
import { Cols, Loading, Page, Panel, Stat, StatusChip, mono } from "../components/common";
import { MetricChart } from "../components/charts";
import { useApi, useJobEvents, useSystem } from "../hooks";
import { api, fmt } from "../services/api";
import type { Job } from "../types";

const LEVEL_COLOR: Record<string, string> = { error: "error.main", warning: "warning.main", info: "text.primary" };

export default function JobDetail() {
  const { id } = useParams();
  const navigate = useNavigate();
  const diagnose = useSearchParams()[0].get("diagnose") === "1";
  const { data: job, error, loading, reload } = useApi<Job>(`/api/training/jobs/${id}`, 1500);
  const { events, connected } = useJobEvents(id);
  const { current: sys, history: sysHistory } = useSystem();
  const [actionError, setActionError] = useState<string | null>(null);
  const [register, setRegister] = useState<string | null>(null);
  const logRef = useRef<HTMLDivElement>(null);

  const logs = useMemo(() => {
    const lines: { ts: number; level: string; text: string }[] = [];
    for (const e of events) {
      if (e.type === "log") lines.push({ ts: e.ts, level: e.level ?? "info", text: e.message ?? "" });
      else if (e.type === "status") lines.push({ ts: e.ts, level: e.status === "failed" ? "error" : "info", text: `status → ${e.status}` });
      else if (e.type === "epoch") {
        const r = e as any;
        const score = r.val_map50_95 != null ? `mAP50 ${(r.val_map50 * 100).toFixed(2)}%  mAP50-95 ${(r.val_map50_95 * 100).toFixed(2)}%` : `val_acc ${(r.val_accuracy * 100).toFixed(2)}%`;
        lines.push({ ts: e.ts, level: "info", text: `epoch ${r.epoch}  train_loss ${r.train_loss.toFixed(4)}  val_loss ${r.val_loss.toFixed(4)}  ${score}  lr ${r.lr.toExponential(2)}  ${r.epoch_time_s}s${r.is_best ? "  ★ best" : ""}` });
      }
    }
    return lines;
  }, [events]);
  const lastProgress = useMemo(() => [...events].reverse().find((e) => e.type === "progress"), [events]);
  useEffect(() => { const el = logRef.current; if (el) el.scrollTop = el.scrollHeight; }, [logs.length]);

  const act = async (action: "stop" | "resume") => {
    try { await api(`/api/training/jobs/${id}/${action}`, { method: "POST" }); setActionError(null); reload(); }
    catch (e: any) { setActionError(e.message); }
  };
  const remove = async () => {
    if (!confirm("Delete this experiment and its checkpoints?")) return;
    try { await api(`/api/training/jobs/${id}`, { method: "DELETE" }); navigate("/experiments"); } catch (e: any) { setActionError(e.message); }
  };
  const doRegister = async () => {
    try { await api("/api/models/register", { json: { job_id: id, name: register } }); navigate("/registry"); }
    catch (e: any) { setActionError(e.message); setRegister(null); }
  };

  const h = job?.history ?? [];
  const running = job?.status === "running" || job?.status === "stopping";
  const hasCheckpoint = h.length > 0;
  const gpu = sys?.gpu.gpus[0];
  const t0 = sysHistory[0]?.t ?? 0;
  const batchPct = running && lastProgress?.epoch === (job?.current_epoch ?? 0) + 1 ? (lastProgress.step! / lastProgress.steps!) : 0;
  const overall = job ? Math.min(1, (job.current_epoch + batchPct) / job.total_epochs) * 100 : 0;
  const cfg = job?.config;
  const detection = cfg?.task === "detection";
  const lossParts = detection && h.length ? Object.keys(h[0]).filter((k) => /^train_.+_loss$/.test(k)) : [];

  return (
    <Page title={job?.name ?? "Training job"}
      subtitle={job ? `${job.architecture_display} · ${job.dataset} · created ${fmt.date(job.created_at)}` : undefined}
      actions={job && <>
        <StatusChip status={job.status} />
        {(job.status === "running" || job.status === "queued") && <Button color="warning" variant="outlined" onClick={() => act("stop")}>Stop</Button>}
        {(job.status === "stopped" || job.status === "failed") && <Button variant="outlined" onClick={() => act("resume")}>{hasCheckpoint ? "Resume" : "Restart"}</Button>}
        {hasCheckpoint && !running && <Button component={RouterLink} to={`/evaluation?job=${job.id}`}>Evaluate</Button>}
        {h.length > 1 && <Button component={RouterLink} to={job.config?.task === "detection" ? `/jobs/${job.id}?diagnose=1` : `/debugger?source=job:${job.id}&tab=diagnostics`}>Diagnose</Button>}
        {hasCheckpoint && !running && <Button variant="contained" onClick={() => setRegister(job.name.replace(/[^\w .-]/g, "_"))}>Register model</Button>}
        {!running && job.status !== "queued" && <Button color="error" onClick={remove}>Delete</Button>}
      </>}>
      <Loading error={error} loading={loading && !job}>
        {job && (
          <Box sx={{ display: "grid", gap: 2 }}>
            {actionError && <Alert severity="error" onClose={() => setActionError(null)}>{actionError}</Alert>}
            {job.status === "failed" && <Alert severity="error"><b>Training failed.</b><pre style={{ margin: "4px 0 0", whiteSpace: "pre-wrap", ...mono }}>{job.error}</pre></Alert>}
            {job.status === "queued" && <Alert severity="info">Waiting for a free worker…</Alert>}
            <Panel>
              <Box sx={{ display: "flex", justifyContent: "space-between", mb: 0.5 }}>
                <Typography variant="body2">Epoch {Math.min(job.current_epoch + (running ? 1 : 0), job.total_epochs)} of {job.total_epochs}
                  {running && lastProgress ? ` · batch ${lastProgress.step}/${lastProgress.steps} · running loss ${lastProgress.loss?.toFixed(4)}` : ""}</Typography>
                <Typography variant="body2" color="text.secondary">{overall.toFixed(0)}% · {connected ? "live" : "reconnecting…"}</Typography>
              </Box>
              <LinearProgress variant="determinate" value={overall} sx={{ height: 8, borderRadius: 4 }}
                color={job.status === "failed" ? "error" : job.status === "completed" ? "success" : "primary"} />
            </Panel>
            <Cols min={150}>
              {detection ? <>
                <Stat label="Best mAP50-95" value={fmt.pct(job.best_metrics?.val_map50_95, 2)} hint={job.best_metrics?.epoch ? `epoch ${job.best_metrics.epoch}` : undefined} color="primary.main" />
                <Stat label="mAP50" value={fmt.pct(job.best_metrics?.val_map50, 2)} hint="at the best epoch" />
                <Stat label="Precision / recall" value={`${fmt.pct(job.best_metrics?.val_precision, 1)} / ${fmt.pct(job.best_metrics?.val_recall, 1)}`} hint="at the best epoch" />
              </> : <>
                <Stat label="Best val accuracy" value={fmt.pct(job.best_metrics?.val_accuracy, 2)} hint={job.best_metrics?.epoch ? `epoch ${job.best_metrics.epoch}` : undefined} color="primary.main" />
                <Stat label="Best val loss" value={fmt.num(job.best_metrics?.val_loss)} hint="at the best epoch" />
                <Stat label="Val F1 (macro)" value={fmt.pct(job.best_metrics?.val_f1, 2)} hint="at the best epoch" />
              </>}
              <Stat label="Learning rate" value={h.length ? h[h.length - 1].lr.toExponential(2) : "–"} />
              <Stat label="Training time" value={fmt.duration(job.duration_s || h.reduce((a, r) => a + r.epoch_time_s, 0) || null)}
                hint={h.length ? `${(h.reduce((a, r) => a + r.epoch_time_s, 0) / h.length).toFixed(1)} s / epoch${job.split_counts?.train ? ` · ${(job.split_counts.train / (h.reduce((a, r) => a + r.epoch_time_s, 0) / h.length)).toFixed(0)} img/s` : ""}` : undefined} />
              <Stat label="Device" value={job.environment?.device ?? cfg?.device ?? "–"} hint={job.environment?.gpu_name} />
            </Cols>
            <Cols min={420}>
              <Panel title="Loss"><MetricChart data={h} series={[{ key: "train_loss", label: "train" }, { key: "val_loss", label: "validation" }]} xLabel="epoch" /></Panel>
              {detection
                ? <Panel title="mAP (validation)"><MetricChart data={h} percent series={[{ key: "val_map50", label: "mAP50" }, { key: "val_map50_95", label: "mAP50-95" }]} xLabel="epoch" /></Panel>
                : <Panel title="Accuracy"><MetricChart data={h} percent series={[{ key: "train_accuracy", label: "train" }, { key: "val_accuracy", label: "validation" }]} xLabel="epoch" /></Panel>}
              {detection && lossParts.length > 0 && <Panel title="Training loss components"><MetricChart data={h} series={lossParts.map((k) => ({ key: k, label: k.replace(/^train_|_loss$/g, "") }))} xLabel="epoch" /></Panel>}
              {!detection && h.some((r: any) => r.grad_norm != null) && <Panel title="Gradient norm"><MetricChart data={h} log series={[{ key: "grad_norm", label: "mean per step" }, { key: "grad_norm_max", label: "max in the epoch" }]} xLabel="epoch" /></Panel>}
              <Panel title={detection ? "Precision / recall / F1 (validation)" : "Precision / recall / F1 (validation, macro)"}><MetricChart data={h} percent series={[{ key: "val_precision", label: "precision" }, { key: "val_recall", label: "recall" }, { key: "val_f1", label: "F1" }]} xLabel="epoch" /></Panel>
              <Panel title="Learning rate"><MetricChart data={h} series={[{ key: "lr", label: "learning rate" }]} xLabel="epoch" /></Panel>
              <Panel title={`GPU (live)${gpu ? ` · ${gpu.utilization}% · ${fmt.int(gpu.memory_used_mb)} MB` : ""}`}>
                <MetricChart height={240} xKey="s" xLabel="seconds" yDomain={[0, 100]}
                  data={sysHistory.map((p) => ({ s: Math.round((p.t - t0) / 1000), gpu: p.gpu, gpuMem: +p.gpuMem.toFixed(1) }))}
                  series={[{ key: "gpu", label: "utilization %" }, { key: "gpuMem", label: "memory %" }]} />
              </Panel>
              <Panel title="Configuration">
                <Box sx={{ display: "flex", gap: 0.5, flexWrap: "wrap", mb: 1 }}>
                  {cfg && [
                    `${cfg.optimizer.name} lr ${cfg.optimizer.lr}`, `scheduler ${cfg.scheduler.name}`, `loss ${cfg.loss.name}`, `batch ${cfg.batch_size}`,
                    `${cfg.data.image_size}px`, `amp ${cfg.amp}`, `seed ${cfg.seed}`, cfg.model.pretrained ? "pretrained" : "from scratch",
                    ...(cfg.model.freeze_backbone ? ["frozen backbone"] : []), ...(cfg.grad_accum_steps > 1 ? [`accum ×${cfg.grad_accum_steps}`] : []),
                  ].map((t) => <Chip key={t} size="small" label={t} variant="outlined" />)}
                </Box>
                <Box component="pre" sx={{ ...mono, m: 0, maxHeight: 178, overflow: "auto", color: "text.secondary" }}>{JSON.stringify({ config: cfg, environment: job.environment, mlflow_run_id: job.mlflow_run_id, split_counts: job.split_counts }, null, 2)}</Box>
              </Panel>
            </Cols>
            {diagnose && <Panel title="Training diagnostics"><Diagnostics jobId={job.id} /></Panel>}
            <Panel title="Training log">
              <Box ref={logRef} sx={{ ...mono, height: 300, overflow: "auto", bgcolor: "action.hover", borderRadius: 1, p: 1.5, whiteSpace: "pre-wrap" }}>
                {logs.length === 0 ? <Typography variant="body2" color="text.secondary">No output yet.</Typography> : logs.map((l, i) => (
                  <Box key={i} sx={{ color: LEVEL_COLOR[l.level] ?? "text.primary" }}>
                    <Box component="span" sx={{ color: "text.secondary" }}>{new Date(l.ts * 1000).toLocaleTimeString()} </Box>{l.text}
                  </Box>
                ))}
              </Box>
            </Panel>
          </Box>
        )}
      </Loading>
      <Dialog open={register !== null} onClose={() => setRegister(null)} fullWidth maxWidth="xs">
        <DialogTitle>Register model</DialogTitle>
        <DialogContent sx={{ pt: "8px !important" }}>
          <Typography variant="body2" color="text.secondary" sx={{ mb: 2 }}>Copies the best checkpoint into the model registry. Reusing a name creates a new version.</Typography>
          <TextField label="Model name" value={register ?? ""} onChange={(e) => setRegister(e.target.value)} fullWidth autoFocus />
        </DialogContent>
        <DialogActions><Button onClick={() => setRegister(null)}>Cancel</Button><Button variant="contained" onClick={doRegister} disabled={!register?.trim()}>Register</Button></DialogActions>
      </Dialog>
    </Page>
  );
}
