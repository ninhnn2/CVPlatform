import { useState } from "react";
import { Link as RouterLink } from "react-router-dom";
import {
  Alert, Box, Button, Checkbox, Chip, Dialog, DialogActions, DialogContent, DialogTitle, FormControlLabel, Link, MenuItem, Table, TableBody,
  TableCell, TableHead, TableRow, TextField, Tooltip, Typography,
} from "@mui/material";
import { Cols, Empty, Loading, Page, Panel, StatusChip, mono } from "../components/common";
import { useApi } from "../hooks";
import { api, fmt } from "../services/api";
import type { Artifact, RegisteredModel } from "../types";

type Rknn = { available: boolean; reason: string | null; platforms: string[] };

const STAGE_COLOR: Record<string, "default" | "success" | "warning"> = { production: "success", staging: "warning" };

function ExportDialog({ model, formats, rknn, onClose }: { model: RegisteredModel; formats: string[]; rknn: Rknn; onClose: () => void }) {
  const size = model.metadata?.input_size?.[2] ?? 224;
  const detection = model.metadata?.task === "detection";
  const [o, setO] = useState({ format: "onnx", batch_size: 1, image_size: size, image_height: size, dynamic_batch: true,
    opset: 17, input_name: "input", output_name: "logits", validate_output: true, target_platform: "rv1106", quantize: true, calibration_images: 100 });
  const [error, setError] = useState<string | null>(null);
  const submit = async () => {
    const { image_height, ...rest } = o;
    try { await api(`/api/models/${model.id}/export`, { json: detection ? o : rest }); onClose(); } catch (e: any) { setError(e.message); }
  };
  const onnx = o.format === "onnx";
  const rk = o.format === "rknn";
  const int8Only = o.target_platform.startsWith("rv");
  return (
    <Dialog open onClose={onClose} fullWidth maxWidth="sm">
      <DialogTitle>Export {model.name} v{model.version}</DialogTitle>
      <DialogContent sx={{ pt: "8px !important" }}>
        <Cols min={160} gap={1.5}>
          <TextField select label="Format" value={o.format} onChange={(e) => setO({ ...o, format: e.target.value })}>
            {formats.filter((f) => f !== "rknn" || detection).map((f) => <MenuItem key={f} value={f}>{({ pth: "PyTorch checkpoint (.pth)", torchscript: "TorchScript", onnx: "ONNX", rknn: "RKNN (Rockchip NPU)" } as any)[f] ?? f}</MenuItem>)}
          </TextField>
          <TextField label={detection ? "Input width (px)" : "Input size (px)"} type="number" value={o.image_size} onChange={(e) => setO({ ...o, image_size: Number(e.target.value) })} />
          {detection && <TextField label="Input height (px)" type="number" value={o.image_height} onChange={(e) => setO({ ...o, image_height: Number(e.target.value) })} />}
          {!rk && <TextField label="Batch size" type="number" value={o.batch_size} onChange={(e) => setO({ ...o, batch_size: Number(e.target.value) })} />}
          {rk && <TextField select label="Rockchip SoC" value={o.target_platform} onChange={(e) => setO({ ...o, target_platform: e.target.value, quantize: e.target.value.startsWith("rv") || o.quantize })}>
            {rknn.platforms.map((p) => <MenuItem key={p} value={p}>{p.toUpperCase()}</MenuItem>)}
          </TextField>}
          {rk && o.quantize && <TextField label="Calibration images" type="number" value={o.calibration_images} onChange={(e) => setO({ ...o, calibration_images: Number(e.target.value) })} />}
          {onnx && <TextField label="Opset version" type="number" value={o.opset} onChange={(e) => setO({ ...o, opset: Number(e.target.value) })} />}
          {onnx && <TextField label="Input name" value={o.input_name} onChange={(e) => setO({ ...o, input_name: e.target.value })} />}
          {onnx && <TextField label="Output name" value={o.output_name} onChange={(e) => setO({ ...o, output_name: e.target.value })} />}
        </Cols>
        <Box sx={{ mt: 1 }}>
          {onnx && <FormControlLabel control={<Checkbox checked={o.dynamic_batch} onChange={(e) => setO({ ...o, dynamic_batch: e.target.checked })} />} label="Dynamic batch dimension" />}
          <FormControlLabel control={<Checkbox checked={o.validate_output} onChange={(e) => setO({ ...o, validate_output: e.target.checked })} />}
            label={onnx ? "Validate with ONNX Runtime" : rk ? "Compare with the trained model in the simulator" : "Validate by reloading"} />
          {rk && <FormControlLabel control={<Checkbox checked={o.quantize} disabled={int8Only} onChange={(e) => setO({ ...o, quantize: e.target.checked })} />} label="INT8 quantisation" />}
        </Box>
        {rk && !rknn.available && <Alert severity="warning" sx={{ mb: 1 }}>{rknn.reason}</Alert>}
        {rk && rknn.available && <Alert severity="info" sx={{ mb: 1 }}>
          Use the shape of the camera picture: 640 x 384 for 16:9 costs 40 % less than 640 x 640. The simulator is not the board: measure speed and accuracy there too.</Alert>}
        <Typography variant="caption" color="text.secondary">
          The file carries its own metadata (architecture, input size, classes, normalization, dataset version, experiment id); a .metadata.json copy is saved next to it.
        </Typography>
        {error && <Alert severity="error" sx={{ mt: 1.5 }}>{error}</Alert>}
      </DialogContent>
      <DialogActions><Button onClick={onClose}>Cancel</Button><Button variant="contained" onClick={submit} disabled={rk && !rknn.available}>Export</Button></DialogActions>
    </Dialog>
  );
}

function Detail({ id, formats, rknn, onChanged }: { id: string; formats: string[]; rknn: Rknn; onChanged: () => void }) {
  const { data: m, error, loading, reload } = useApi<RegisteredModel>(`/api/registry/${id}`, 2000);
  const [exporting, setExporting] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const stage = async (s: string) => { await api(`/api/registry/${id}`, { method: "PATCH", json: { stage: s } }); reload(); onChanged(); };
  const remove = async () => {
    if (!confirm("Delete this registered model and its exported artifacts?")) return;
    try { await api(`/api/registry/${id}`, { method: "DELETE" }); onChanged(); } catch (e: any) { setActionError(e.message); }
  };
  const validation = (a: Artifact) => {
    if (a.status !== "completed") return a.error ?? "";
    const v = a.validation;
    if (v.checked && v.boxes_float !== undefined)
      return `${v.passed ? "passed" : "FAILED"} · ${v.enough_boxes ? `same boxes ${(100 * v.agreement).toFixed(0)} % (${v.boxes_float} on ${v.tested_images} images)` : "too few boxes to compare"} · ${v.runtime}`;
    return v.checked ? `${v.passed ? "passed" : "FAILED"} · max |Δ| ${Number(v.max_abs_diff).toExponential(1)} · ${v.runtime}` : "not validated";
  };
  return (
    <Loading error={error} loading={loading && !m}>
      {m && (
        <Panel title={`${m.name} · v${m.version}`} actions={<>
          <TextField select label="Stage" value={m.stage} onChange={(e) => stage(e.target.value)} sx={{ minWidth: 130 }}>
            {["none", "staging", "production", "archived"].map((s) => <MenuItem key={s} value={s}>{s}</MenuItem>)}
          </TextField>
          <Button variant="contained" onClick={() => setExporting(true)}>Export</Button>
          <Button color="error" onClick={remove}>Delete</Button>
        </>}>
          {actionError && <Alert severity="error" sx={{ mb: 1 }}>{actionError}</Alert>}
          <Cols min={320}>
            <Box>
              <Typography variant="subtitle2" gutterBottom>Model</Typography>
              <Box component="pre" sx={{ ...mono, m: 0, maxHeight: 260, overflow: "auto", color: "text.secondary" }}>{JSON.stringify({ metrics: m.metrics, ...m.metadata }, null, 2)}</Box>
            </Box>
            <Box sx={{ minWidth: 0 }}>
              <Typography variant="subtitle2" gutterBottom>Exported artifacts</Typography>
              {m.artifacts?.length ? (
                <Box sx={{ overflowX: "auto" }}><Table size="small">
                  <TableHead><TableRow><TableCell>Format</TableCell><TableCell>Status</TableCell><TableCell align="right">Size</TableCell><TableCell>Validation</TableCell><TableCell /></TableRow></TableHead>
                  <TableBody>
                    {[...m.artifacts].reverse().map((a) => (
                      <TableRow key={a.id}>
                        <TableCell>{a.format}{a.format === "onnx" && a.options.opset ? ` · opset ${a.options.opset}` : a.format === "rknn" ? ` · ${a.options.target_platform}` : ""}</TableCell>
                        <TableCell><StatusChip status={a.status} /></TableCell>
                        <TableCell align="right">{fmt.bytes(a.size_bytes)}</TableCell>
                        <TableCell sx={{ color: a.status === "failed" || a.validation?.passed === false ? "error.main" : "text.secondary", maxWidth: 200 }}>
                          <Tooltip title={validation(a)}><Typography variant="caption" noWrap component="div">{validation(a)}</Typography></Tooltip>
                        </TableCell>
                        <TableCell align="right" sx={{ whiteSpace: "nowrap" }}>
                          {a.status === "completed" && <>
                            <Button href={`/api/artifacts/${a.id}/download`}>Download</Button>
                            <Button href={`/api/artifacts/${a.id}/download?metadata=true`}>Metadata</Button>
                          </>}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table></Box>
              ) : <Empty>No exports yet.</Empty>}
            </Box>
          </Cols>
          {exporting && <ExportDialog model={m} formats={formats} rknn={rknn} onClose={() => { setExporting(false); reload(); }} />}
        </Panel>
      )}
    </Loading>
  );
}

export default function Registry() {
  const { data, error, loading, reload } = useApi<{ export_formats: string[]; rknn: Rknn; models: RegisteredModel[] }>("/api/registry", 4000);
  const [selected, setSelected] = useState<string | null>(null);
  const current = data?.models.some((m) => m.id === selected) ? selected : data?.models[0]?.id ?? null;
  return (
    <Page title="Model registry" subtitle="Versioned trained models, promoted from experiments and exported for deployment">
      <Loading error={error} loading={loading && !data}>
        <Box sx={{ display: "grid", gap: 2 }}>
          <Panel>
            {data?.models.length ? (
              <Box sx={{ overflowX: "auto" }}>
                <Table size="small">
                  <TableHead><TableRow><TableCell>Model</TableCell><TableCell>Version</TableCell><TableCell>Stage</TableCell><TableCell>Architecture</TableCell>
                    <TableCell>Experiment</TableCell><TableCell align="right">Val accuracy</TableCell><TableCell align="right">Artifacts</TableCell><TableCell>Registered</TableCell></TableRow></TableHead>
                  <TableBody>
                    {data.models.map((m) => (
                      <TableRow key={m.id} hover selected={m.id === current} onClick={() => setSelected(m.id)} sx={{ cursor: "pointer" }}>
                        <TableCell sx={{ fontWeight: 600 }}>{m.name}</TableCell><TableCell>v{m.version}</TableCell>
                        <TableCell><Chip size="small" label={m.stage} color={STAGE_COLOR[m.stage] ?? "default"} variant="outlined" /></TableCell>
                        <TableCell>{m.architecture}</TableCell>
                        <TableCell><Link component={RouterLink} to={`/jobs/${m.job_id}`} onClick={(e) => e.stopPropagation()}>{m.experiment_name}</Link></TableCell>
                        <TableCell align="right">{fmt.pct(m.metrics.val_accuracy as number, 2)}</TableCell>
                        <TableCell align="right">{m.num_artifacts}</TableCell><TableCell>{fmt.date(m.created_at)}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </Box>
            ) : <Empty>No registered models. Open a finished training job and choose "Register model".</Empty>}
          </Panel>
          {current && data && <Detail key={current} id={current} formats={data.export_formats} rknn={data.rknn} onChanged={reload} />}
        </Box>
      </Loading>
    </Page>
  );
}
