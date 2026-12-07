import { useEffect, useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  Alert, Box, Button, Chip, LinearProgress, ListSubheader, MenuItem, Tab, Table, TableBody, TableCell, TableHead, TableRow, Tabs, TextField, Typography,
} from "@mui/material";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip as ChartTooltip, XAxis, YAxis } from "recharts";
import { Cols, Empty, Loading, Page, Panel, Stat, mono } from "../components/common";
import { MetricChart } from "../components/charts";
import { useApi } from "../hooks";
import { api, fmt } from "../services/api";

interface Layer {
  name: string; type: string; input_shape: number[] | null; output_shape: number[]; params: number; trainable: number;
  activation_bytes: number; spatial: boolean; detail?: string; macs?: number;
}
interface LayerTable {
  architecture: string; origin: string; input_shape: number[]; num_classes: number; total_params: number; trainable_params: number;
  weights_mb_fp32: number; activations_mb_fp32: number; macs: number; default_cam_layer: string | null; layers: Layer[]; classes: string[] | null;
}
interface Sources { jobs: { source: string; label: string; dataset: string; status: string }[]; zoo: { source: string; label: string }[] }
interface Pred { class: string; index: number; probability: number }
type ImageInput = { file?: File; datasetPath?: string; preview: string } | null;

const TYPE_COLOR: Record<string, string> = {
  Conv2d: "#4fd1c5", Linear: "#f6ad55", BatchNorm2d: "#63b3ed", ReLU: "#68d391", ReLU6: "#68d391", Hardswish: "#68d391", SiLU: "#68d391",
  MaxPool2d: "#b794f4", AvgPool2d: "#b794f4", AdaptiveAvgPool2d: "#b794f4", Dropout: "#a0aec0",
};
const shape = (s: number[] | null) => (s ? s.slice(1).join("×") : "–");

function Predictions({ preds }: { preds: Pred[] }) {
  return (
    <Box>
      {preds.map((p, i) => (
        <Box key={p.index} sx={{ mb: 0.75 }}>
          <Box sx={{ display: "flex", justifyContent: "space-between" }}>
            <Typography variant="body2" sx={{ fontWeight: i === 0 ? 700 : 400 }} noWrap>{p.class}</Typography>
            <Typography variant="body2" sx={{ fontVariantNumeric: "tabular-nums" }}>{fmt.pct(p.probability, 1)}</Typography>
          </Box>
          <LinearProgress variant="determinate" value={p.probability * 100} color={i === 0 ? "primary" : "inherit"} sx={{ height: 5, borderRadius: 3 }} />
        </Box>
      ))}
    </Box>
  );
}

/** Upload an image, or pick one from the dataset the job was trained on. */
function ImagePicker({ source, value, onChange }: { source: string; value: ImageInput; onChange: (v: ImageInput) => void }) {
  const samples = useApi<{ dataset_id: string | null; classes?: string[]; items: { path: string; label: number | null }[] }>(
    source.startsWith("job:") ? `/api/debug/samples?source=${encodeURIComponent(source)}&limit=18` : null);
  return (
    <Panel title="Input image" actions={<Button variant="outlined" component="label">Upload image<input hidden type="file" accept="image/*"
      onChange={(e) => { const f = e.target.files?.[0]; if (f) onChange({ file: f, preview: URL.createObjectURL(f) }); }} /></Button>}>
      {samples.data?.dataset_id && samples.data.items.length > 0 && (
        <>
          <Typography variant="caption" color="text.secondary">From the validation split of the job's dataset (true class in the tooltip):</Typography>
          <Box sx={{ display: "flex", gap: 0.5, flexWrap: "wrap", mt: 0.5 }}>
            {samples.data.items.map((it) => {
              const url = `/api/datasets/${samples.data!.dataset_id}/image?path=${encodeURIComponent(it.path)}&size=96&boxes=false`;
              const active = value?.datasetPath === it.path;
              return <img key={it.path} src={url} alt="" title={it.label != null ? samples.data!.classes?.[it.label] : it.path}
                onClick={() => onChange({ datasetPath: it.path, preview: url.replace("size=96", "size=256") })}
                style={{ width: 52, height: 52, objectFit: "cover", borderRadius: 4, cursor: "pointer", outline: active ? "2px solid #4fd1c5" : "none" }} />;
            })}
          </Box>
        </>
      )}
      {!value && <Empty>{source.startsWith("zoo:") ? "Upload any photo: these weights were trained on ImageNet (1000 everyday classes)." : "Pick or upload an image."}</Empty>}
    </Panel>
  );
}

function form(source: string, image: NonNullable<ImageInput>, extra: Record<string, string | undefined>) {
  const f = new FormData();
  f.append("source", source);
  if (image.file) f.append("file", image.file); else if (image.datasetPath) f.append("dataset_path", image.datasetPath);
  Object.entries(extra).forEach(([k, v]) => { if (v !== undefined && v !== "") f.append(k, v); });
  return f;
}

function Architecture({ table, onInspect }: { table: LayerTable; onInspect: (layer: string) => void }) {
  const maxParams = Math.max(...table.layers.map((l) => l.params), 1);
  const maxAct = Math.max(...table.layers.map((l) => l.activation_bytes), 1);
  const [filter, setFilter] = useState("");
  const rows = table.layers.filter((l) => !filter || l.type === filter);
  const types = [...new Set(table.layers.map((l) => l.type))];
  return (
    <Box sx={{ display: "grid", gap: 2 }}>
      <Cols min={150}>
        <Stat label="Parameters" value={fmt.big(table.total_params)} hint={`${fmt.big(table.trainable_params)} trainable`} />
        <Stat label="Weights (FP32)" value={`${table.weights_mb_fp32} MB`} hint={`${(table.weights_mb_fp32 / 2).toFixed(1)} MB FP16 · ${(table.weights_mb_fp32 / 4).toFixed(1)} MB INT8`} />
        <Stat label="MACs / image" value={fmt.big(table.macs)} hint="conv + linear multiply-accumulates" />
        <Stat label="Activations (FP32)" value={`${table.activations_mb_fp32} MB`} hint="all layer outputs, one image" />
        <Stat label="Input" value={shape(table.input_shape)} hint={`${table.num_classes} classes`} />
        <Stat label="Layers" value={table.layers.length} hint={`${types.length} layer types`} />
      </Cols>
      <Panel title="Network graph (execution order)">
        <Typography variant="caption" color="text.secondary">Each block is one layer; width = number of output channels (log scale), colour = layer type. Click a block to inspect its feature maps.</Typography>
        <Box sx={{ display: "flex", flexWrap: "wrap", gap: "3px", mt: 1, alignItems: "flex-end" }}>
          {table.layers.map((l) => {
            const ch = l.output_shape[1] ?? 1;
            return (
              <Box key={l.name} title={`${l.name}\n${l.type} → ${shape(l.output_shape)}${l.detail ? `\n${l.detail}` : ""}\n${fmt.int(l.params)} parameters`}
                onClick={() => onInspect(l.name)}
                sx={{ width: 8 + Math.log2(ch + 1) * 4, height: l.spatial ? 14 + Math.log2((l.output_shape[2] ?? 1) + 1) * 6 : 14,
                  bgcolor: TYPE_COLOR[l.type] ?? "#718096", borderRadius: 0.5, cursor: "pointer", opacity: 0.9, "&:hover": { opacity: 1, outline: "2px solid #fff" } }} />
            );
          })}
        </Box>
        <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap", mt: 1 }}>
          {types.map((t) => <Chip key={t} size="small" label={t} onClick={() => setFilter(filter === t ? "" : t)} variant={filter === t ? "filled" : "outlined"}
            sx={{ borderColor: TYPE_COLOR[t] ?? "#718096", "& .MuiChip-label": { fontSize: 11 } }} />)}
        </Box>
        <Typography variant="caption" color="text.secondary">Block height = spatial size of the output. Skip connections are not drawn: the list is the order layers run in, not the wiring.</Typography>
      </Panel>
      <Panel title={`Layers${filter ? ` · ${filter}` : ""}`}>
        <Box sx={{ maxHeight: 520, overflow: "auto" }}>
          <Table size="small" stickyHeader>
            <TableHead><TableRow><TableCell>#</TableCell><TableCell>Name</TableCell><TableCell>Type</TableCell><TableCell>Input</TableCell><TableCell>Output</TableCell>
              <TableCell>Detail</TableCell><TableCell align="right">Parameters</TableCell><TableCell align="right">MACs</TableCell><TableCell align="right">Output memory</TableCell><TableCell /></TableRow></TableHead>
            <TableBody>
              {rows.map((l) => (
                <TableRow key={l.name} hover>
                  <TableCell>{table.layers.indexOf(l) + 1}</TableCell><TableCell sx={mono}>{l.name}</TableCell>
                  <TableCell><Box component="span" sx={{ width: 8, height: 8, borderRadius: "50%", display: "inline-block", mr: 0.75, bgcolor: TYPE_COLOR[l.type] ?? "#718096" }} />{l.type}</TableCell>
                  <TableCell sx={mono}>{shape(l.input_shape)}</TableCell><TableCell sx={mono}>{shape(l.output_shape)}</TableCell>
                  <TableCell><Typography variant="caption" color="text.secondary">{l.detail}</Typography></TableCell>
                  <TableCell align="right" sx={{ background: `linear-gradient(to left, rgba(79,209,197,0.25) ${(l.params / maxParams) * 100}%, transparent 0)` }}>{fmt.int(l.params)}{l.params !== l.trainable ? " ❄" : ""}</TableCell>
                  <TableCell align="right">{l.macs ? fmt.big(l.macs) : ""}</TableCell>
                  <TableCell align="right" sx={{ background: `linear-gradient(to left, rgba(246,173,85,0.25) ${(l.activation_bytes / maxAct) * 100}%, transparent 0)` }}>{fmt.bytes(l.activation_bytes)}</TableCell>
                  <TableCell><Button onClick={() => onInspect(l.name)}>Inspect</Button></TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </Box>
        <Typography variant="caption" color="text.secondary">❄ = frozen parameters. MACs are counted for convolution and linear layers only.</Typography>
      </Panel>
    </Box>
  );
}

function FeatureMaps({ source, table, image, setImage, layer, setLayer }: { source: string; table: LayerTable; image: ImageInput; setImage: (v: ImageInput) => void; layer: string; setLayer: (l: string) => void }) {
  const [res, setRes] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [order, setOrder] = useState("strongest");
  useEffect(() => {
    if (!image || !layer) return;
    let stale = false;
    setBusy(true); setError(null);
    api("/api/debug/activations", { method: "POST", body: form(source, image, { layer, order, max_channels: "64" }) })
      .then((r) => { if (!stale) setRes(r); }).catch((e) => { if (!stale) setError(e.message); }).finally(() => { if (!stale) setBusy(false); });
    return () => { stale = true; };
  }, [source, image, layer, order]);
  const hist = useMemo(() => res?.histogram.counts.map((c: number, i: number) => ({ x: +((res.histogram.edges[i] + res.histogram.edges[i + 1]) / 2).toPrecision(3), count: c })) ?? [], [res]);
  const means = useMemo(() => (res?.channel_means ?? []).map((m: number, i: number) => ({ channel: i, mean: m })), [res]);
  return (
    <Box sx={{ display: "grid", gap: 2 }}>
      <Cols min={380}>
        <ImagePicker source={source} value={image} onChange={setImage} />
        <Panel title="Layer">
          <Cols min={200} gap={1.5}>
            <TextField select label="Layer" value={layer} onChange={(e) => setLayer(e.target.value)}>
              {table.layers.map((l, i) => <MenuItem key={l.name} value={l.name}>{i + 1}. {l.name} · {l.type} · {shape(l.output_shape)}</MenuItem>)}
            </TextField>
            <TextField select label="Channels shown" value={order} onChange={(e) => setOrder(e.target.value)}>
              <MenuItem value="strongest">64 strongest</MenuItem><MenuItem value="index">first 64 by index</MenuItem>
            </TextField>
          </Cols>
          {res && (
            <Box sx={{ display: "flex", gap: 2, mt: 1.5, flexWrap: "wrap" }}>
              <Box><Typography variant="caption" color="text.secondary">network input</Typography><br /><img src={res.input_image} alt="input" style={{ width: 150, imageRendering: "pixelated", borderRadius: 4 }} /></Box>
              {res.mean_map && <Box><Typography variant="caption" color="text.secondary">mean over channels</Typography><br /><img src={res.mean_map} alt="mean" style={{ width: 150, imageRendering: "pixelated", borderRadius: 4 }} /></Box>}
              <Box sx={{ flex: 1, minWidth: 180 }}><Typography variant="caption" color="text.secondary">prediction</Typography><Predictions preds={res.predictions} /></Box>
            </Box>
          )}
        </Panel>
      </Cols>
      {busy && <LinearProgress />}
      {error && <Alert severity="error">{error}</Alert>}
      {res && (
        <>
          <Cols min={140}>
            <Stat label="Output shape" value={shape(res.output_shape)} hint={res.type} />
            <Stat label="Mean / std" value={`${res.stats.mean.toFixed(3)} / ${res.stats.std.toFixed(3)}`} />
            <Stat label="Range" value={`${res.stats.min.toFixed(2)} … ${res.stats.max.toFixed(2)}`} />
            <Stat label="Exactly zero" value={fmt.pct(res.stats.zero_fraction, 1)} hint="share of all output values" />
            {res.dead_channels != null && <Stat label="Silent channels" value={`${res.dead_channels} / ${res.channels}`} hint="all-zero for this image" color={res.dead_channels / res.channels > 0.3 ? "warning.main" : undefined} />}
            <Stat label="NaN / Inf" value={`${res.stats.nan} / ${res.stats.inf}`} color={res.stats.nan || res.stats.inf ? "error.main" : "success.main"} />
          </Cols>
          <Cols min={420}>
            {res.grid ? (
              <Panel title={`Feature maps (${res.shown_channels.length} of ${res.channels} channels)`}>
                <img src={res.grid} alt="feature maps" style={{ width: "100%", imageRendering: "pixelated", borderRadius: 4 }} />
                <Typography variant="caption" color="text.secondary">Each tile is one channel, coloured from its own minimum (dark) to maximum (yellow). Order: {order === "strongest" ? "strongest mean activation first" : "channel index"} — channels {res.shown_channels.slice(0, 12).join(", ")}…</Typography>
              </Panel>
            ) : (
              <Panel title="Output vector">
                <ResponsiveContainer width="100%" height={260}>
                  <BarChart data={(res.vector ?? []).map((v: number, i: number) => ({ i, v }))}><CartesianGrid strokeDasharray="3 3" stroke="rgba(128,128,128,0.25)" />
                    <XAxis dataKey="i" tick={{ fontSize: 10, fill: "#8b949e" }} /><YAxis tick={{ fontSize: 10, fill: "#8b949e" }} width={44} />
                    <ChartTooltip contentStyle={{ background: "#161b22", border: "1px solid #30363d", fontSize: 12 }} /><Bar dataKey="v" fill="#4fd1c5" isAnimationActive={false} /></BarChart>
                </ResponsiveContainer>
              </Panel>
            )}
            <Box sx={{ display: "grid", gap: 2, alignContent: "start" }}>
              <Panel title="Activation histogram">
                <ResponsiveContainer width="100%" height={200}>
                  <BarChart data={hist}><CartesianGrid strokeDasharray="3 3" stroke="rgba(128,128,128,0.25)" />
                    <XAxis dataKey="x" tick={{ fontSize: 10, fill: "#8b949e" }} /><YAxis tick={{ fontSize: 10, fill: "#8b949e" }} width={52} scale="sqrt" />
                    <ChartTooltip contentStyle={{ background: "#161b22", border: "1px solid #30363d", fontSize: 12 }} /><Bar dataKey="count" fill="#63b3ed" isAnimationActive={false} /></BarChart>
                </ResponsiveContainer>
                <Typography variant="caption" color="text.secondary">Distribution of every value this layer outputs for this image (y axis is square-root scaled).</Typography>
              </Panel>
              {means.length > 0 && (
                <Panel title="Mean activation per channel">
                  <ResponsiveContainer width="100%" height={180}>
                    <BarChart data={means}><CartesianGrid strokeDasharray="3 3" stroke="rgba(128,128,128,0.25)" />
                      <XAxis dataKey="channel" tick={{ fontSize: 10, fill: "#8b949e" }} /><YAxis tick={{ fontSize: 10, fill: "#8b949e" }} width={44} />
                      <ChartTooltip contentStyle={{ background: "#161b22", border: "1px solid #30363d", fontSize: 12 }} /><Bar dataKey="mean" fill="#f6ad55" isAnimationActive={false} /></BarChart>
                  </ResponsiveContainer>
                </Panel>
              )}
            </Box>
          </Cols>
        </>
      )}
    </Box>
  );
}

function Explain({ source, table, image, setImage }: { source: string; table: LayerTable; image: ImageInput; setImage: (v: ImageInput) => void }) {
  const [method, setMethod] = useState("gradcam");
  const [layer, setLayer] = useState(table.default_cam_layer ?? "");
  const [target, setTarget] = useState("");
  const [res, setRes] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const convs = table.layers.filter((l) => l.spatial);
  useEffect(() => { setLayer(table.default_cam_layer ?? ""); setTarget(""); setRes(null); }, [source]);  // eslint-disable-line
  useEffect(() => {
    if (!image) return;
    let stale = false;
    setBusy(true); setError(null);
    api("/api/debug/explain", { method: "POST", body: form(source, image, { method, layer: method === "saliency" ? undefined : layer, target }) })
      .then((r) => { if (!stale) setRes(r); }).catch((e) => { if (!stale) setError(e.message); }).finally(() => { if (!stale) setBusy(false); });
    return () => { stale = true; };
  }, [source, image, method, layer, target]);
  return (
    <Box sx={{ display: "grid", gap: 2 }}>
      <Cols min={380}>
        <ImagePicker source={source} value={image} onChange={setImage} />
        <Panel title="Explanation">
          <Cols min={170} gap={1.5}>
            <TextField select label="Method" value={method} onChange={(e) => setMethod(e.target.value)}>
              <MenuItem value="gradcam">Grad-CAM</MenuItem><MenuItem value="gradcam++">Grad-CAM++</MenuItem><MenuItem value="saliency">Saliency (input gradient)</MenuItem>
            </TextField>
            <TextField select label="Feature-map layer" value={layer} onChange={(e) => setLayer(e.target.value)} disabled={method === "saliency"}>
              {convs.map((l) => <MenuItem key={l.name} value={l.name}>{l.name} · {l.type} · {shape(l.output_shape)}</MenuItem>)}
            </TextField>
            {table.classes ? (
              <TextField select label="Explain class" value={target} onChange={(e) => setTarget(e.target.value)} slotProps={{ inputLabel: { shrink: true }, select: { displayEmpty: true } }}>
                <MenuItem value="">predicted class</MenuItem>{table.classes.map((c, i) => <MenuItem key={c} value={String(i)}>{c}</MenuItem>)}
              </TextField>
            ) : <TextField label="Explain class index (blank = predicted)" value={target} onChange={(e) => setTarget(e.target.value.replace(/\D/g, ""))} />}
          </Cols>
          <Typography variant="caption" color="text.secondary" sx={{ display: "block", mt: 1 }}>
            Grad-CAM weights a layer's feature maps by how much each one raises the class score; the last convolution gives the most class-specific (and coarsest) map,
            earlier layers give sharper but less specific ones. Saliency is the gradient of the class score with respect to each input pixel.
            To check whether the model relies on a cue, set Explain class to the class you suspect: on a correctly classified image the predicted class shows evidence for the right answer.
          </Typography>
        </Panel>
      </Cols>
      {busy && <LinearProgress />}
      {error && <Alert severity="error">{error}</Alert>}
      {res && (
        <Cols min={300}>
          <Panel title="Input"><img src={res.input_image} alt="input" style={{ width: "100%", maxWidth: 360, imageRendering: "pixelated", borderRadius: 4 }} /></Panel>
          <Panel title={`${res.method} for “${res.target_class}”`}>
            <img src={res.overlay} alt="overlay" style={{ width: "100%", maxWidth: 360, imageRendering: "pixelated", borderRadius: 4 }} />
            <Typography variant="caption" color="text.secondary" sx={{ display: "block" }}>layer {res.layer} · heat-map resolution {res.heatmap_shape.join("×")} · red = raises the class score most</Typography>
          </Panel>
          <Panel title="Heat map and prediction">
            <img src={res.heatmap} alt="heat map" style={{ width: "100%", maxWidth: 200, imageRendering: "pixelated", borderRadius: 4 }} />
            <Predictions preds={res.predictions} />
          </Panel>
        </Cols>
      )}
      {res?.resolution_hint && (
        <Alert severity="warning" sx={{ py: 0 }}
          action={res.finer_layer && res.finer_layer !== layer && method !== "saliency"
            ? <Button size="small" color="inherit" sx={{ whiteSpace: "nowrap" }} onClick={() => setLayer(res.finer_layer)}>Use {res.finer_layer}</Button> : undefined}>
          {res.resolution_hint}
        </Alert>
      )}
      {res && <Alert severity="info" sx={{ py: 0 }}>{res.note}</Alert>}
    </Box>
  );
}

function Gradients({ source }: { source: string }) {
  const [res, setRes] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [split, setSplit] = useState("train");
  const [seed, setSeed] = useState(0);
  const run = async (s = seed) => {
    setBusy(true); setError(null);
    try { setRes(await api("/api/debug/gradients", { json: { source, split, batch_size: 32, seed: s } })); } catch (e: any) { setError(e.message); } finally { setBusy(false); }
  };
  useEffect(() => { setRes(null); }, [source]);
  if (!source.startsWith("job:")) return <Alert severity="info">Gradient analysis needs labelled data: open a training job (not a pretrained zoo model).</Alert>;
  const grad = res?.layers.filter((l: any) => l.grad_norm != null).map((l: any, i: number) => ({ i: i + 1, name: l.name, grad: l.grad_norm, ratio: l.update_ratio })) ?? [];
  const maxG = Math.max(...grad.map((g: any) => g.grad), 1e-12);
  return (
    <Box sx={{ display: "grid", gap: 2 }}>
      <Panel>
        <Box sx={{ display: "flex", gap: 1.5, alignItems: "center", flexWrap: "wrap" }}>
          <TextField select label="Batch from" value={split} onChange={(e) => setSplit(e.target.value)} sx={{ minWidth: 120 }}>
            {["train", "val", "test"].map((s) => <MenuItem key={s} value={s}>{s}</MenuItem>)}
          </TextField>
          <Button variant="contained" onClick={() => run()} disabled={busy}>Run forward + backward on a batch of 32</Button>
          <Button onClick={() => { const s = seed + 1; setSeed(s); run(s); }} disabled={busy || !res}>Another batch</Button>
          <Typography variant="caption" color="text.secondary">Runs on CPU with the best checkpoint in training mode; nothing is updated or saved.</Typography>
        </Box>
      </Panel>
      {busy && <LinearProgress />}
      {error && <Alert severity="error">{error}</Alert>}
      {res && (
        <>
          <Cols min={150}>
            <Stat label="Loss on this batch" value={res.loss.toFixed(4)} hint={`accuracy ${fmt.pct(res.accuracy, 1)}`} />
            <Stat label="Global gradient norm" value={res.global_grad_norm?.toExponential(2) ?? "–"} />
            <Stat label="Weight layers" value={res.layers.length} />
            <Stat label="Activation layers" value={res.activations.length} />
          </Cols>
          {res.findings.length ? res.findings.map((f: any) => <Alert key={f.title} severity={f.severity}><b>{f.title}.</b> {f.detail}</Alert>)
            : <Alert severity="success">No warning signs on this batch: gradients are finite and reach every layer.</Alert>}
          <Cols min={420}>
            <Panel title="Gradient norm per layer (input → output)">
              <MetricChart data={grad} xKey="i" xLabel="weight layer" log series={[{ key: "grad", label: "gradient norm" }, { key: "ratio", label: "gradient / weight norm" }]} height={260} />
              <Typography variant="caption" color="text.secondary">Log scale. A curve that falls steeply towards layer 1 means early layers get little signal (vanishing); spikes mean exploding gradients.</Typography>
            </Panel>
            <Panel title="Inactive units per activation layer">
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={res.activations.map((a: any, i: number) => ({ i: i + 1, name: a.name, zero: +(a.zero_fraction * 100).toFixed(1), dead: +((a.dead_units / Math.max(a.units, 1)) * 100).toFixed(1) }))}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(128,128,128,0.25)" /><XAxis dataKey="i" tick={{ fontSize: 10, fill: "#8b949e" }} />
                  <YAxis tick={{ fontSize: 10, fill: "#8b949e" }} width={40} domain={[0, 100]} unit="%" />
                  <ChartTooltip contentStyle={{ background: "#161b22", border: "1px solid #30363d", fontSize: 12 }} labelFormatter={(l: any, p: any) => p?.[0]?.payload?.name ?? l} />
                  <Bar dataKey="zero" name="values ≤ 0" fill="#63b3ed" isAnimationActive={false} /><Bar dataKey="dead" name="units never active in the batch" fill="#fc8181" isAnimationActive={false} />
                </BarChart>
              </ResponsiveContainer>
              <Typography variant="caption" color="text.secondary">About half the values of a ReLU being zero is normal. Units that never fire on any image of the batch (red) are candidates for dead neurons.</Typography>
            </Panel>
          </Cols>
          <Panel title="Weights and gradients">
            <Box sx={{ maxHeight: 420, overflow: "auto" }}>
              <Table size="small" stickyHeader>
                <TableHead><TableRow><TableCell>Layer</TableCell><TableCell>Shape</TableCell><TableCell align="right">Weight mean</TableCell><TableCell align="right">Weight std</TableCell>
                  <TableCell align="right">Gradient norm</TableCell><TableCell align="right">Grad / weight</TableCell><TableCell align="right">NaN/Inf</TableCell></TableRow></TableHead>
                <TableBody>
                  {res.layers.map((l: any) => (
                    <TableRow key={l.name}>
                      <TableCell sx={mono}>{l.name}{!l.trainable ? " ❄" : ""}</TableCell><TableCell sx={mono}>{l.shape.join("×")}</TableCell>
                      <TableCell align="right">{l.weight_mean.toExponential(2)}</TableCell><TableCell align="right">{l.weight_std.toExponential(2)}</TableCell>
                      <TableCell align="right" sx={{ background: l.grad_norm != null ? `linear-gradient(to left, rgba(79,209,197,0.25) ${Math.max(2, (Math.log10(l.grad_norm / maxG + 1e-9) + 9) / 9 * 100)}%, transparent 0)` : undefined }}>{l.grad_norm?.toExponential(2) ?? "–"}</TableCell>
                      <TableCell align="right">{l.update_ratio?.toExponential(2) ?? "–"}</TableCell>
                      <TableCell align="right" sx={{ color: l.weight_nan_inf || l.grad_nan_inf ? "error.main" : undefined }}>{(l.weight_nan_inf ?? 0) + (l.grad_nan_inf ?? 0)}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </Box>
          </Panel>
        </>
      )}
    </Box>
  );
}

export function Diagnostics({ jobId }: { jobId: string }) {
  const d = useApi<{ job: string; epochs: number; findings: any[]; disclaimer: string; note?: string }>(`/api/debug/diagnostics/${jobId}`);
  return (
    <Loading error={d.error} loading={d.loading}>
      {d.data && (
        <Box sx={{ display: "grid", gap: 1.5 }}>
          <Alert severity="info" sx={{ py: 0 }}>{d.data.disclaimer}</Alert>
          {d.data.note && <Typography color="text.secondary">{d.data.note}</Typography>}
          {!d.data.findings.length && !d.data.note && <Alert severity="success">No warning signs in the {d.data.epochs} recorded epochs.</Alert>}
          {d.data.findings.map((f) => (
            <Panel key={f.id} title={<><Chip size="small" label={f.severity} color={f.severity === "error" ? "error" : f.severity === "warning" ? "warning" : "info"} sx={{ mr: 1 }} />{f.title}</>}>
              <Typography variant="body2"><b>Evidence:</b> {f.evidence}</Typography>
              <Typography variant="body2" sx={{ mt: 0.5 }}>{f.explanation}</Typography>
              <Typography variant="body2" sx={{ mt: 0.5, fontWeight: 600 }}>What to check next</Typography>
              <ul style={{ margin: 0, paddingLeft: 18 }}>{f.next_steps.map((s: string) => <li key={s}><Typography variant="body2">{s}</Typography></li>)}</ul>
            </Panel>
          ))}
        </Box>
      )}
    </Loading>
  );
}

export default function Debugger() {
  const [params, setParams] = useSearchParams();
  const sources = useApi<Sources>("/api/debug/sources");
  const source = params.get("source") ?? "";
  const tab = params.get("tab") ?? "architecture";
  const table = useApi<LayerTable>(source ? `/api/debug/layers?source=${encodeURIComponent(source)}` : null);
  // The picked image and layer belong to one model: reading them through `source` means a model
  // switch never sends the previous model's image or layer name to the new one.
  const [pick, setPick] = useState<{ source: string; image: ImageInput; layer: string }>({ source: "", image: null, layer: "" });
  const image = pick.source === source ? pick.image : null;
  const layer = pick.source === source ? pick.layer : "";
  const setImage = (v: ImageInput) => setPick((p) => ({ source, image: v, layer: p.source === source ? p.layer : "" }));
  const setLayer = (l: string) => setPick((p) => ({ source, image: p.source === source ? p.image : null, layer: l }));
  const set = (patch: Record<string, string>) => { const n = new URLSearchParams(params); Object.entries(patch).forEach(([k, v]) => n.set(k, v)); setParams(n, { replace: true }); };
  useEffect(() => { if (table.data && !table.data.layers.some((l) => l.name === layer)) setLayer(table.data.layers.find((l) => l.type === "Conv2d")?.name ?? table.data.layers[0]?.name ?? ""); }, [table.data, source]);  // eslint-disable-line
  useEffect(() => {
    if (!source && sources.data) { const first = sources.data.jobs[0]?.source ?? sources.data.zoo.find((z) => z.source === "zoo:resnet18")?.source ?? sources.data.zoo[0]?.source; if (first) set({ source: first }); }
  }, [sources.data]);  // eslint-disable-line
  return (
    <Page title="Model Debugger" subtitle="Look inside a classification CNN: layers, feature maps, what drives a prediction, gradient health, and a reading of the training curves">
      <Loading error={sources.error} loading={sources.loading}>
        <Box sx={{ display: "grid", gap: 2 }}>
          <Panel>
            <TextField select label="Model" value={source} onChange={(e) => set({ source: e.target.value })} sx={{ minWidth: 380, maxWidth: "100%" }}>
              <ListSubheader>Trained on this platform (best checkpoint)</ListSubheader>
              {sources.data?.jobs.map((j) => <MenuItem key={j.source} value={j.source}>{j.label} · {j.dataset}</MenuItem>)}
              {!sources.data?.jobs.length && <MenuItem disabled>no classification job with a checkpoint yet</MenuItem>}
              <ListSubheader>Model zoo</ListSubheader>
              {sources.data?.zoo.map((z) => <MenuItem key={z.source} value={z.source}>{z.label}</MenuItem>)}
            </TextField>
            {table.data && <Typography variant="caption" color="text.secondary" sx={{ ml: 1.5 }}>{table.data.architecture} · {table.data.origin}</Typography>}
          </Panel>
          <Tabs value={tab} onChange={(_, v) => set({ tab: v })} variant="scrollable">
            <Tab value="architecture" label="Architecture" /><Tab value="features" label="Feature maps" /><Tab value="explain" label="Grad-CAM / saliency" />
            <Tab value="gradients" label="Gradients" /><Tab value="diagnostics" label="Training diagnostics" />
          </Tabs>
          <Loading error={table.error} loading={table.loading}>
            {table.data && tab === "architecture" && <Architecture table={table.data} onInspect={(l) => { setLayer(l); set({ tab: "features" }); }} />}
            {table.data && tab === "features" && <FeatureMaps source={source} table={table.data} image={image} setImage={setImage} layer={layer} setLayer={setLayer} />}
            {table.data && tab === "explain" && <Explain source={source} table={table.data} image={image} setImage={setImage} />}
            {table.data && tab === "gradients" && <Gradients source={source} />}
            {table.data && tab === "diagnostics" && (source.startsWith("job:") ? <Diagnostics jobId={source.slice(4)} />
              : <Alert severity="info">Training diagnostics read a job's training curves: open a training job.</Alert>)}
          </Loading>
        </Box>
      </Loading>
    </Page>
  );
}
