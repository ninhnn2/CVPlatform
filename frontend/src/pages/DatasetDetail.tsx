import { useState } from "react";
import { Link as RouterLink, useParams } from "react-router-dom";
import {
  Alert, Box, Button, Checkbox, Chip, FormControlLabel, MenuItem, Pagination, Table, TableBody, TableCell, TableHead, TableRow,
  TextField, Tooltip, Typography,
} from "@mui/material";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip as ChartTooltip, XAxis, YAxis } from "recharts";
import { ANY, Cols, Empty, Loading, Page, Panel, Stat, StatusChip, mono } from "../components/common";
import { useApi } from "../hooks";
import { api, fmt } from "../services/api";
import type { Dataset, ImageItem } from "../types";

const PAGE = 48;

function Browser({ ds }: { ds: Dataset }) {
  const [version, setVersion] = useState("");
  const [split, setSplit] = useState("");
  const [cls, setCls] = useState("");
  const [only, setOnly] = useState("");
  const [page, setPage] = useState(1);
  const q = new URLSearchParams({ offset: String((page - 1) * PAGE), limit: String(PAGE) });
  if (version) q.set("version_id", version);
  if (split) q.set("split", split);
  if (cls !== "") q.set("class_index", cls);
  if (only) q.set("only", only);
  const { data, error } = useApi<{ total: number; items: ImageItem[] }>(`/api/datasets/${ds.id}/images?${q}`);
  const pick = (set: (v: string) => void) => (e: any) => { set(e.target.value); setPage(1); };
  return (
    <Panel title="Image browser">
      <Box sx={{ display: "flex", gap: 1.5, flexWrap: "wrap", mb: 2 }}>
        <TextField select {...ANY} label="Version" value={version} onChange={pick(setVersion)} sx={{ minWidth: 130 }}>
          <MenuItem value="">all images</MenuItem>
          {ds.versions?.map((v) => <MenuItem key={v.id} value={v.id}>v{v.version}</MenuItem>)}
        </TextField>
        <TextField select {...ANY} label="Split" value={split} onChange={pick(setSplit)} sx={{ minWidth: 110 }}>
          <MenuItem value="">any</MenuItem>{["train", "val", "test"].map((s) => <MenuItem key={s} value={s}>{s}</MenuItem>)}
        </TextField>
        <TextField select {...ANY} label="Class" value={cls} onChange={pick(setCls)} sx={{ minWidth: 150 }}>
          <MenuItem value="">any</MenuItem>{ds.classes?.map((c, i) => <MenuItem key={c} value={String(i)}>{c}</MenuItem>)}
        </TextField>
        <TextField select {...ANY} label="Show" value={only} onChange={pick(setOnly)} sx={{ minWidth: 130 }}>
          <MenuItem value="">everything</MenuItem><MenuItem value="corrupt">corrupt only</MenuItem><MenuItem value="duplicate">duplicates only</MenuItem>
        </TextField>
        <Typography variant="body2" color="text.secondary" sx={{ alignSelf: "center" }}>{data ? `${fmt.int(data.total)} images` : ""}</Typography>
      </Box>
      {error && <Alert severity="error">{error}</Alert>}
      {data?.total === 0 && <Empty>No images match these filters.</Empty>}
      <Box sx={{ display: "grid", gap: 1, gridTemplateColumns: "repeat(auto-fill, minmax(112px, 1fr))" }}>
        {data?.items.map((it) => (
          <Tooltip key={it.path} title={<span>{it.path}<br />{it.ok ? `${it.width}×${it.height}` : it.error}{it.duplicate_of ? <><br />duplicate of {it.duplicate_of}</> : null}</span>}>
            <Box sx={{ border: 1, borderColor: it.ok ? "divider" : "error.main", borderRadius: 1, overflow: "hidden", bgcolor: "action.hover" }}>
              {it.ok
                ? <img src={`/api/datasets/${ds.id}/image?path=${encodeURIComponent(it.path)}&size=160`} loading="lazy" alt={it.path}
                    style={{ width: "100%", aspectRatio: "1", objectFit: "cover", display: "block" }} />
                : <Box sx={{ aspectRatio: "1", display: "flex", alignItems: "center", justifyContent: "center", color: "error.main" }}>corrupt</Box>}
              <Typography variant="caption" noWrap sx={{ display: "block", px: 0.5 }}>
                {it.label != null ? ds.classes?.[it.label] : `${it.num_boxes ?? 0} boxes`}{it.split ? ` · ${it.split}` : ""}
              </Typography>
            </Box>
          </Tooltip>
        ))}
      </Box>
      {data && data.total > PAGE && <Pagination sx={{ mt: 2 }} count={Math.ceil(data.total / PAGE)} page={page} onChange={(_, p) => setPage(p)} />}
    </Panel>
  );
}

function NewVersion({ ds, onDone }: { ds: Dataset; onDone: () => void }) {
  const hasPredefined = Object.keys(ds.stats?.predefined_splits ?? {}).length > 0;
  const [f, setF] = useState({ train: 0.7, val: 0.2, test: 0.1, seed: 42, use_predefined: false, drop_duplicates: true, notes: "" });
  const [error, setError] = useState<string | null>(null);
  const sum = f.train + f.val + f.test;
  const num = (k: "train" | "val" | "test" | "seed") => (e: any) => setF({ ...f, [k]: Number(e.target.value) });
  const create = async () => {
    try { await api(`/api/datasets/${ds.id}/versions`, { json: f }); setError(null); onDone(); } catch (e: any) { setError(e.message); }
  };
  return (
    <Box sx={{ display: "flex", gap: 1.5, flexWrap: "wrap", alignItems: "center", mt: 2 }}>
      {(["train", "val", "test"] as const).map((k) => (
        <TextField key={k} label={k} type="number" value={f[k]} onChange={num(k)} disabled={f.use_predefined} sx={{ width: 90 }}
          slotProps={{ htmlInput: { step: 0.05, min: 0, max: 1 } }} />
      ))}
      <TextField label="seed" type="number" value={f.seed} onChange={num("seed")} disabled={f.use_predefined} sx={{ width: 90 }} />
      <TextField label="notes" value={f.notes} onChange={(e) => setF({ ...f, notes: e.target.value })} sx={{ minWidth: 160, flex: 1 }} />
      <FormControlLabel control={<Checkbox checked={f.drop_duplicates} onChange={(e) => setF({ ...f, drop_duplicates: e.target.checked })} />} label="drop duplicates" />
      {hasPredefined && <FormControlLabel control={<Checkbox checked={f.use_predefined} onChange={(e) => setF({ ...f, use_predefined: e.target.checked })} />} label="use the dataset's own splits" />}
      <Button variant="contained" onClick={create} disabled={!f.use_predefined && Math.abs(sum - 1) > 1e-6}>Create version</Button>
      {!f.use_predefined && Math.abs(sum - 1) > 1e-6 && <Typography variant="caption" color="error">ratios sum to {sum.toFixed(2)}, must be 1</Typography>}
      {error && <Alert severity="error" sx={{ width: "100%" }}>{error}</Alert>}
    </Box>
  );
}

export default function DatasetDetail() {
  const { id } = useParams();
  const { data: ds, error, loading, reload } = useApi<Dataset>(`/api/datasets/${id}`, 4000);
  const s = ds?.stats, v = ds?.validation;
  return (
    <Page title={ds?.name ?? "Dataset"} subtitle={ds ? <>{ds.description || "No description"} · <span style={mono}>{ds.root_path}</span></> : undefined}
      actions={ds && <><StatusChip status={ds.status} /><Button component={RouterLink} to="/datasets">Back</Button></>}>
      <Loading error={error} loading={loading && !ds}>
        {ds?.status === "processing" && <Alert severity="info">Indexing and validating images…</Alert>}
        {ds?.status === "invalid" && <Alert severity="error">{ds.error}</Alert>}
        {ds?.status === "ready" && s && v && (
          <Box sx={{ display: "grid", gap: 2 }}>
            <Cols min={150}>
              <Stat label="Images" value={fmt.int(ds.num_images)} hint={fmt.bytes(ds.total_bytes)} />
              <Stat label="Classes" value={ds.num_classes} hint={`${ds.format} · ${ds.task}`} />
              <Stat label="Resolution" value={s.width ? `${s.width.mean.toFixed(0)}×${s.height!.mean.toFixed(0)}` : "–"}
                hint={s.width ? `mean · ${s.width.min}×${s.height!.min} to ${s.width.max}×${s.height!.max}` : undefined} />
              <Stat label="Corrupt" value={v.num_corrupt} color={v.num_corrupt ? "error.main" : "success.main"} />
              <Stat label="Duplicates" value={v.num_duplicates} color={v.num_duplicates ? "warning.main" : "success.main"} />
              {s.num_boxes != null && <Stat label="Boxes" value={fmt.int(s.num_boxes)} />}
            </Cols>
            {v.warnings.map((w) => <Alert key={w} severity="warning">{w}</Alert>)}
            {ds.task === "unlabeled" && <Alert severity="info" action={<Button component={RouterLink} to="/labeling">Auto Labeling</Button>}>These images have no labels yet. Create a label project to label them with a model and review the result.</Alert>}
            {ds.task === "detection" && <Alert severity="info" action={<Button component={RouterLink} to="/labeling">Check labels</Button>}>
              {ds.format === "yolo" ? "This YOLO dataset can be trained directly. " : "Training needs YOLO format: open it in a label project and export. "}A label project also lets a model check these labels.</Alert>}
            <Cols min={380}>
              <Panel title={`Class distribution (${s.count_unit})`}>
                <ResponsiveContainer width="100%" height={Math.max(200, Math.min(520, s.class_counts.length * 24))}>
                  <BarChart data={s.class_counts} layout="vertical" margin={{ left: 10, right: 20 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(128,128,128,0.25)" />
                    <XAxis type="number" tick={{ fontSize: 11, fill: "#8b949e" }} allowDecimals={false} />
                    <YAxis type="category" dataKey="class" width={110} tick={{ fontSize: 11, fill: "#8b949e" }} interval={0} />
                    <ChartTooltip contentStyle={{ background: "#161b22", border: "1px solid #30363d", fontSize: 12, color: "#e6edf3" }} cursor={{ fill: "rgba(128,128,128,0.15)" }} />
                    <Bar dataKey="count" fill="#4fd1c5" isAnimationActive={false} />
                  </BarChart>
                </ResponsiveContainer>
              </Panel>
              <Panel title="Versions">
                <Box sx={{ overflowX: "auto" }}>
                  <Table size="small">
                    <TableHead><TableRow><TableCell>Version</TableCell><TableCell>Split</TableCell><TableCell align="right">Train</TableCell>
                      <TableCell align="right">Val</TableCell><TableCell align="right">Test</TableCell><TableCell>Notes</TableCell><TableCell /></TableRow></TableHead>
                    <TableBody>
                      {ds.versions?.map((ver) => (
                        <TableRow key={ver.id}>
                          <TableCell><Chip size="small" label={`v${ver.version}`} /></TableCell>
                          <TableCell>{ver.split_config.ratios ? `${ver.split_config.ratios.train}/${ver.split_config.ratios.val}/${ver.split_config.ratios.test} · seed ${ver.split_config.seed}` : "dataset's own"}</TableCell>
                          <TableCell align="right">{fmt.int(ver.counts.train)}</TableCell><TableCell align="right">{fmt.int(ver.counts.val)}</TableCell>
                          <TableCell align="right">{fmt.int(ver.counts.test)}</TableCell><TableCell>{ver.notes}</TableCell>
                          <TableCell align="right">{(ds.task === "classification" || (ds.task === "detection" && ds.format === "yolo")) && <Button component={RouterLink} to={`/train?version=${ver.id}${ds.task === "detection" ? "&task=detection" : ""}`}>Train</Button>}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </Box>
                <NewVersion ds={ds} onDone={reload} />
              </Panel>
            </Cols>
            <Browser ds={ds} />
          </Box>
        )}
      </Loading>
    </Page>
  );
}
