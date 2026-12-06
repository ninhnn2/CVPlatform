import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { Alert, Box, Button, LinearProgress, MenuItem, Table, TableBody, TableCell, TableHead, TableRow, TextField, Typography } from "@mui/material";
import { Cols, Empty, Loading, Page, Panel, Stat, StatusChip } from "../components/common";
import { ConfusionMatrix, MetricChart } from "../components/charts";
import { useApi } from "../hooks";
import { api, fmt } from "../services/api";
import type { Evaluation, Job } from "../types";
import { BOX_COLORS } from "./AnnotationQA";

/** Curves share an x grid so several classes can be drawn in one chart. */
function curveRows(curves: { x: number[]; y: number[] }[]) {
  const rows: Record<string, number>[] = [];
  curves.forEach((c, k) => c.x.forEach((x, i) => rows.push({ x, [`c${k}`]: c.y[i] })));
  return rows.sort((a, b) => a.x - b.x);
}

function Inference({ jobId }: { jobId: string }) {
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<any>(null);
  const [conf, setConf] = useState(0.25);
  const [last, setLast] = useState<File | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const run = async (file: File) => {
    setPreview(URL.createObjectURL(file)); setBusy(true); setError(null); setResult(null); setLast(file);
    const form = new FormData();
    form.append("file", file); form.append("job_id", jobId); form.append("top_k", "5"); form.append("conf", String(conf));
    try { setResult(await api("/api/evaluation/predict", { method: "POST", body: form })); }
    catch (e: any) { setError(e.message); } finally { setBusy(false); }
  };
  return (
    <Panel title="Try an image" actions={<Button variant="outlined" component="label">Upload image<input hidden type="file" accept="image/*" onChange={(e) => e.target.files?.[0] && run(e.target.files[0])} /></Button>}>
      {!preview && <Empty>Upload an image to run it through the best checkpoint of this job.</Empty>}
      {preview && (
        <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap" }}>
          {result?.task === "detection" ? (
            <svg viewBox={`0 0 ${result.width} ${result.height}`} style={{ width: "min(100%, 640px)", borderRadius: 6 }}>
              <image href={preview} x={0} y={0} width={result.width} height={result.height} />
              {result.boxes.map((b: any, i: number) => {
                const c = BOX_COLORS[b.index % BOX_COLORS.length], u = result.width / 640, fs = 13 * u;
                const x = b.box[0] * result.width, y = b.box[1] * result.height;
                const label = `${b.class} ${(b.confidence * 100).toFixed(0)}%`;
                return (
                  <g key={i}>
                    <rect x={x} y={y} width={(b.box[2] - b.box[0]) * result.width} height={(b.box[3] - b.box[1]) * result.height} fill="none" stroke={c} strokeWidth={2 * u} />
                    <rect x={x} y={y - fs * 1.3} width={label.length * fs * 0.6 + 6 * u} height={fs * 1.3} fill={c} />
                    <text x={x + 3 * u} y={y - fs * 0.3} fontSize={fs} fill="#0b0e13" fontFamily="ui-monospace, monospace">{label}</text>
                  </g>
                );
              })}
            </svg>
          ) : <img src={preview} alt="uploaded" style={{ maxWidth: 220, maxHeight: 220, borderRadius: 6, objectFit: "contain" }} />}
          <Box sx={{ flex: 1, minWidth: 220 }}>
            {busy && <LinearProgress />}
            {error && <Alert severity="error">{error}</Alert>}
            {result?.task === "detection" && (
              <Box>
                <Box sx={{ display: "flex", gap: 1, alignItems: "center", mb: 1 }}>
                  <TextField label="Confidence ≥" type="number" value={conf} onChange={(e) => setConf(Number(e.target.value))} sx={{ width: 130 }} slotProps={{ htmlInput: { step: 0.05, min: 0.01, max: 0.99 } }} />
                  <Button onClick={() => last && run(last)}>Run again</Button>
                </Box>
                <Typography variant="body2">{result.boxes.length} detection(s)</Typography>
                {result.boxes.slice(0, 30).map((b: any, i: number) => <Typography key={i} variant="caption" sx={{ display: "block" }} color="text.secondary">{b.class} · {(b.confidence * 100).toFixed(1)}%</Typography>)}
              </Box>
            )}
            {result?.predictions?.map((p: any, i: number) => (
              <Box key={p.class} sx={{ mb: 1 }}>
                <Box sx={{ display: "flex", justifyContent: "space-between" }}>
                  <Typography variant="body2" sx={{ fontWeight: i === 0 ? 700 : 400 }}>{p.class}</Typography>
                  <Typography variant="body2" sx={{ fontVariantNumeric: "tabular-nums" }}>{fmt.pct(p.probability, 2)}</Typography>
                </Box>
                <LinearProgress variant="determinate" value={p.probability * 100} color={i === 0 ? "primary" : "inherit"} sx={{ height: 6, borderRadius: 3 }} />
              </Box>
            ))}
          </Box>
        </Box>
      )}
    </Panel>
  );
}

function DetectionReport({ m, split }: { m: any; split: string }) {
  const cm = m.detection_confusion;
  return (
    <>
      <Cols min={150}>
        <Stat label="mAP50" value={fmt.pct(m.map50, 2)} hint={`${fmt.int(m.num_samples)} ${split} images`} color="primary.main" />
        <Stat label="mAP50-95" value={fmt.pct(m.map50_95, 2)} />
        <Stat label="Precision" value={fmt.pct(m.precision, 2)} hint="at the best-F1 confidence" />
        <Stat label="Recall" value={fmt.pct(m.recall, 2)} />
        <Stat label="F1" value={fmt.pct(m.f1, 2)} />
        <Stat label="Objects" value={fmt.int(m.num_instances)} hint={m.speed_ms_per_image?.inference != null ? `${m.speed_ms_per_image.inference} ms inference / image` : undefined} />
      </Cols>
      <Cols min={420}>
        <Panel title="Per-class metrics">
          <Box sx={{ maxHeight: 420, overflow: "auto" }}>
            <Table size="small" stickyHeader>
              <TableHead><TableRow><TableCell>Class</TableCell><TableCell align="right">Precision</TableCell><TableCell align="right">Recall</TableCell><TableCell align="right">AP50</TableCell><TableCell align="right">AP50-95</TableCell><TableCell align="right">Objects</TableCell></TableRow></TableHead>
              <TableBody>
                {m.per_class.map((c: any) => (
                  <TableRow key={c.class}><TableCell>{c.class}</TableCell><TableCell align="right">{fmt.pct(c.precision)}</TableCell><TableCell align="right">{fmt.pct(c.recall)}</TableCell>
                    <TableCell align="right">{fmt.pct(c.ap50)}</TableCell><TableCell align="right">{fmt.pct(c.ap50_95)}</TableCell><TableCell align="right">{c.support ?? "–"}</TableCell></TableRow>
                ))}
              </TableBody>
            </Table>
          </Box>
          <Typography variant="caption" color="text.secondary">Classes with no object in this split are not listed.</Typography>
        </Panel>
        {m.pr_curves?.length > 0 && (
          <Panel title="Precision-recall curves (IoU 0.5)">
            <MetricChart xKey="x" xLabel="recall" yDomain={[0, 1]} height={320}
              data={curveRows(m.pr_curves.map((c: any) => ({ x: c.recall, y: c.precision })))}
              series={m.pr_curves.map((c: any, k: number) => ({ key: `c${k}`, label: `${c.class} (AP ${c.ap.toFixed(3)})` }))} />
          </Panel>
        )}
        {cm && (
          <Panel title="Detection confusion matrix">
            <ConfusionMatrix matrix={cm.matrix[0].map((_: number, j: number) => cm.matrix.map((row: number[]) => row[j]))} classes={cm.labels} />
            <Typography variant="caption" color="text.secondary">Row "background" = false positives (a detection where there is no object); column "background" = false negatives (an object that was missed).</Typography>
          </Panel>
        )}
      </Cols>
    </>
  );
}

export default function EvaluationPage() {
  const [params, setParams] = useSearchParams();
  const jobs = useApi<Job[]>("/api/training/jobs");
  const jobId = params.get("job") ?? "";
  const list = useApi<Evaluation[]>(jobId ? `/api/evaluation?job_id=${jobId}` : null, 2000);
  const [selected, setSelected] = useState<string | null>(null);
  const [split, setSplit] = useState("test");
  const [checkpoint, setCheckpoint] = useState("best");
  const [error, setError] = useState<string | null>(null);
  const current = selected ?? list.data?.find((e) => e.status === "completed")?.id ?? null;
  const pending = list.data?.find((e) => e.id === current)?.status;
  const detail = useApi<Evaluation>(current ? `/api/evaluation/${current}` : null, pending && pending !== "completed" && pending !== "failed" ? 1500 : 0);
  useEffect(() => { setSelected(null); }, [jobId]);
  const trained = jobs.data?.filter((j) => j.current_epoch > 0) ?? [];
  const run = async () => {
    try { const ev = await api<Evaluation>("/api/evaluation/run", { json: { job_id: jobId, split, checkpoint } }); setSelected(ev.id); setError(null); list.reload(); }
    catch (e: any) { setError(e.message); }
  };
  const m = detail.data?.status === "completed" ? detail.data.metrics : undefined;
  return (
    <Page title="Model evaluation" subtitle="Metrics, confusion matrix and curves computed from a checkpoint on a dataset split">
      <Loading error={jobs.error} loading={jobs.loading}>
        <Box sx={{ display: "grid", gap: 2 }}>
          <Panel>
            <Box sx={{ display: "flex", gap: 1.5, flexWrap: "wrap", alignItems: "center" }}>
              <TextField select label="Trained experiment" value={trained.some((j) => j.id === jobId) ? jobId : ""} onChange={(e) => setParams({ job: e.target.value })} sx={{ minWidth: 280 }}>
                {trained.map((j) => <MenuItem key={j.id} value={j.id}>{j.name} · {j.architecture_display} · {j.status}</MenuItem>)}
              </TextField>
              <TextField select label="Split" value={split} onChange={(e) => setSplit(e.target.value)} sx={{ minWidth: 100 }}>
                {["train", "val", "test"].map((s) => <MenuItem key={s} value={s}>{s}</MenuItem>)}
              </TextField>
              <TextField select label="Checkpoint" value={checkpoint} onChange={(e) => setCheckpoint(e.target.value)} sx={{ minWidth: 110 }}>
                <MenuItem value="best">best</MenuItem><MenuItem value="last">last</MenuItem>
              </TextField>
              <Button variant="contained" onClick={run} disabled={!jobId}>Run evaluation</Button>
            </Box>
            {error && <Alert severity="error" sx={{ mt: 1.5 }}>{error}</Alert>}
            {trained.length === 0 && <Empty>No trained experiments yet.</Empty>}
          </Panel>
          {jobId && (
            <Panel title="Evaluations of this experiment">
              {list.data?.length ? (
                <Box sx={{ overflowX: "auto" }}>
                  <Table size="small">
                    <TableHead><TableRow><TableCell>When</TableCell><TableCell>Split</TableCell><TableCell>Checkpoint</TableCell><TableCell>Status</TableCell>
                      <TableCell align="right">Samples</TableCell><TableCell align="right">Accuracy / mAP50</TableCell><TableCell align="right">F1</TableCell><TableCell align="right">AUC / mAP50-95</TableCell></TableRow></TableHead>
                    <TableBody>
                      {list.data.map((e) => (
                        <TableRow key={e.id} hover selected={e.id === current} onClick={() => setSelected(e.id)} sx={{ cursor: "pointer" }}>
                          <TableCell>{fmt.date(e.created_at)}</TableCell><TableCell>{e.split}</TableCell><TableCell>{e.checkpoint}</TableCell>
                          <TableCell><StatusChip status={e.status} /></TableCell><TableCell align="right">{fmt.int(e.summary.num_samples)}</TableCell>
                          <TableCell align="right">{fmt.pct(e.summary.accuracy ?? e.summary.map50, 2)}</TableCell><TableCell align="right">{fmt.pct(e.summary.f1, 2)}</TableCell>
                          <TableCell align="right">{e.summary.map50_95 != null ? fmt.pct(e.summary.map50_95, 2) : fmt.num(e.summary.macro_auc, 3)}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </Box>
              ) : <Empty>No evaluations yet. A held-out evaluation is created automatically when training completes.</Empty>}
            </Panel>
          )}
          {detail.data?.status === "failed" && <Alert severity="error">Evaluation failed: {detail.data.error}</Alert>}
          {detail.data && ["queued", "running"].includes(detail.data.status) && <Alert severity="info">Evaluation is {detail.data.status}…</Alert>}
          {m && (m as any).task === "detection" && <DetectionReport m={m as any} split={detail.data!.split} />}
          {m && (m as any).task !== "detection" && (
            <>
              <Cols min={150}>
                <Stat label="Accuracy" value={fmt.pct(m.accuracy, 2)} hint={`${fmt.int(m.num_samples)} ${detail.data!.split} images`} color="primary.main" />
                <Stat label="Precision (macro)" value={fmt.pct(m.precision, 2)} />
                <Stat label="Recall (macro)" value={fmt.pct(m.recall, 2)} />
                <Stat label="F1 (macro)" value={fmt.pct(m.f1, 2)} />
                <Stat label="ROC AUC (macro)" value={fmt.num(m.macro_auc, 3)} />
                <Stat label="Avg precision (macro)" value={fmt.num(m.macro_ap, 3)} />
              </Cols>
              <Cols min={420}>
                <Panel title="Confusion matrix"><ConfusionMatrix matrix={m.confusion_matrix} classes={m.classes} /></Panel>
                <Panel title="Per-class metrics">
                  <Box sx={{ maxHeight: 420, overflow: "auto" }}>
                    <Table size="small" stickyHeader>
                      <TableHead><TableRow><TableCell>Class</TableCell><TableCell align="right">Precision</TableCell><TableCell align="right">Recall</TableCell><TableCell align="right">F1</TableCell><TableCell align="right">Support</TableCell></TableRow></TableHead>
                      <TableBody>
                        {m.per_class.map((c) => (
                          <TableRow key={c.class}><TableCell>{c.class}</TableCell><TableCell align="right">{fmt.pct(c.precision)}</TableCell>
                            <TableCell align="right">{fmt.pct(c.recall)}</TableCell><TableCell align="right">{fmt.pct(c.f1)}</TableCell><TableCell align="right">{c.support}</TableCell></TableRow>
                        ))}
                      </TableBody>
                    </Table>
                  </Box>
                </Panel>
                <Panel title="ROC curves (one-vs-rest)">
                  <MetricChart xKey="x" xLabel="false positive rate" yDomain={[0, 1]} height={300}
                    data={curveRows(m.roc_curves.map((c) => ({ x: c.fpr, y: c.tpr })))}
                    series={m.roc_curves.map((c, k) => ({ key: `c${k}`, label: `${c.class} (AUC ${c.auc.toFixed(3)})` }))} />
                </Panel>
                <Panel title="Precision-recall curves (one-vs-rest)">
                  <MetricChart xKey="x" xLabel="recall" yDomain={[0, 1]} height={300}
                    data={curveRows(m.pr_curves.map((c) => ({ x: c.recall, y: c.precision })))}
                    series={m.pr_curves.map((c, k) => ({ key: `c${k}`, label: `${c.class} (AP ${c.ap.toFixed(3)})` }))} />
                </Panel>
              </Cols>
            </>
          )}
          {jobId && <Inference jobId={jobId} />}
        </Box>
      </Loading>
    </Page>
  );
}
