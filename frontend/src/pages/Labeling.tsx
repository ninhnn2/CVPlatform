import { useEffect, useMemo, useState } from "react";
import { Link as RouterLink, useNavigate, useParams } from "react-router-dom";
import {
  Alert, Autocomplete, Box, Button, Checkbox, Chip, Dialog, DialogActions, DialogContent, DialogTitle, FormControlLabel,
  IconButton, LinearProgress, Link, MenuItem, Table, TableBody, TableCell, TableHead, TableRow, TextField, Tooltip, Typography,
} from "@mui/material";
import DeleteIcon from "@mui/icons-material/DeleteOutlined";
import { ANY, Cols, Empty, Loading, Page, Panel, Stat, StatusChip, mono } from "../components/common";
import { useApi } from "../hooks";
import { api, fmt } from "../services/api";
import type { Dataset } from "../types";

export interface LabelProject {
  id: string; name: string; description: string; dataset_id: string; dataset: string; classes: string[];
  settings: Record<string, number>; created_at: string;
  images: { unreviewed: number; approved: number; rejected: number; total: number };
  annotations: Record<string, number>;
  per_class?: { class: string; index: number; count: number }[];
  flags?: { flag: string; count: number; help: string }[];
  models?: { model: string; boxes: number; mean_confidence: number | null }[];
  flag_help?: Record<string, string>;
}
interface Provider {
  key: string; display_name: string; family: string; vocabulary: "fixed" | "open"; license: string; weights_source: string;
  checkpoints: { id: string; label: string; classes?: string[] }[]; classes: string[]; notes: string;
  available: boolean; unavailable_reason: string | null;
}
interface AutoJob {
  id: string; provider: string; checkpoint: string; model: string; status: string; total: number; processed: number;
  progress: number; num_boxes: number; num_failed: number; failed: { path: string; error: string }[];
  info: any; error: string | null; params: any; created_at: string;
}
interface LabelExport { id: string; number: number; path: string; dataset_id: string | null; options: any; counts: any; created_at: string }

function CreateDialog({ onClose, onDone }: { onClose: () => void; onDone: (id: string) => void }) {
  const datasets = useApi<Dataset[]>("/api/datasets");
  const [name, setName] = useState("");
  const [datasetId, setDatasetId] = useState("");
  const [classes, setClasses] = useState("");
  const [importExisting, setImportExisting] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const usable = datasets.data?.filter((d) => d.status === "ready" && d.task !== "classification") ?? [];
  const ds = usable.find((d) => d.id === datasetId);
  const submit = async () => {
    try {
      const p = await api<LabelProject>("/api/labeling/projects", { json: {
        name, dataset_id: datasetId, import_existing: importExisting,
        classes: classes.split(",").map((c) => c.trim()).filter(Boolean) } });
      onDone(p.id);
    } catch (e: any) { setError(e.message); }
  };
  return (
    <Dialog open onClose={onClose} fullWidth maxWidth="sm">
      <DialogTitle>New label project</DialogTitle>
      <DialogContent sx={{ display: "grid", gap: 2, pt: "8px !important" }}>
        <Typography variant="body2" color="text.secondary">
          A label project holds the boxes for the images of one dataset. The dataset's own files are never changed;
          reviewed labels are exported as a new dataset.
        </Typography>
        <TextField label="Project name" value={name} onChange={(e) => setName(e.target.value)} autoFocus required />
        <TextField select label="Dataset (images to label)" value={datasetId} onChange={(e) => setDatasetId(e.target.value)} required
          helperText={usable.length ? " " : "No image or detection dataset yet: import a folder of images on the Datasets page."}>
          {usable.map((d) => <MenuItem key={d.id} value={d.id}>{d.name} · {fmt.int(d.num_images)} images · {d.task === "unlabeled" ? "no labels" : `${d.format} labels`}</MenuItem>)}
        </TextField>
        {ds && ds.task === "detection" && (
          <FormControlLabel control={<Checkbox checked={importExisting} onChange={(e) => setImportExisting(e.target.checked)} />}
            label="Import the dataset's existing boxes (to check them against a model, or to correct them)" />
        )}
        <TextField label="Classes (comma separated, optional)" value={classes} onChange={(e) => setClasses(e.target.value)}
          helperText="Classes can also be added later, or created when a model run maps onto them." />
        {error && <Alert severity="error">{error}</Alert>}
      </DialogContent>
      <DialogActions><Button onClick={onClose}>Cancel</Button><Button variant="contained" onClick={submit} disabled={!name.trim() || !datasetId}>Create</Button></DialogActions>
    </Dialog>
  );
}

export function ProjectList() {
  const navigate = useNavigate();
  const { data, error, loading, reload } = useApi<LabelProject[]>("/api/labeling/projects", 5000);
  const [open, setOpen] = useState(false);
  const remove = async (p: LabelProject) => {
    if (!confirm(`Delete label project "${p.name}" with all its annotations and review history? Exported datasets are kept.`)) return;
    try { await api(`/api/labeling/projects/${p.id}`, { method: "DELETE" }); reload(); } catch (e: any) { alert(e.message); }
  };
  return (
    <Page title="Auto Labeling" subtitle="Let detection models propose boxes, review them, and export the approved labels as a training dataset"
      actions={<Button variant="contained" onClick={() => setOpen(true)}>New label project</Button>}>
      <Loading error={error} loading={loading && !data}>
        <Panel>
          {data?.length ? (
            <Box sx={{ overflowX: "auto" }}>
              <Table size="small">
                <TableHead><TableRow><TableCell>Project</TableCell><TableCell>Dataset</TableCell><TableCell align="right">Images</TableCell>
                  <TableCell>Reviewed</TableCell><TableCell align="right">Boxes</TableCell><TableCell align="right">Classes</TableCell><TableCell /></TableRow></TableHead>
                <TableBody>
                  {data.map((p) => {
                    const done = p.images.approved + p.images.rejected;
                    const boxes = Object.entries(p.annotations).filter(([k]) => k !== "REJECTED").reduce((a, [, v]) => a + v, 0);
                    return (
                      <TableRow key={p.id} hover>
                        <TableCell><Link component={RouterLink} to={`/labeling/${p.id}`}>{p.name}</Link></TableCell>
                        <TableCell>{p.dataset}</TableCell><TableCell align="right">{fmt.int(p.images.total)}</TableCell>
                        <TableCell sx={{ minWidth: 160 }}>
                          <LinearProgress variant="determinate" value={p.images.total ? (done / p.images.total) * 100 : 0} sx={{ height: 6, borderRadius: 3 }} />
                          <Typography variant="caption" color="text.secondary">{fmt.int(done)} of {fmt.int(p.images.total)}</Typography>
                        </TableCell>
                        <TableCell align="right">{fmt.int(boxes)}</TableCell><TableCell align="right">{p.classes.length}</TableCell>
                        <TableCell align="right" sx={{ whiteSpace: "nowrap" }}>
                          <Button component={RouterLink} to={`/qa/${p.id}`}>Review</Button>
                          <Tooltip title="Delete project"><IconButton size="small" onClick={() => remove(p)}><DeleteIcon fontSize="small" /></IconButton></Tooltip>
                        </TableCell>
                      </TableRow>
                    );
                  })}
                </TableBody>
              </Table>
            </Box>
          ) : <Empty>No label projects yet. Import a folder of images on the Datasets page, then create a project here.</Empty>}
        </Panel>
      </Loading>
      {open && <CreateDialog onClose={() => setOpen(false)} onDone={(id) => navigate(`/labeling/${id}`)} />}
    </Page>
  );
}

type MapRow = { source: string; target: string };

function RunModel({ project, onStarted }: { project: LabelProject; onStarted: () => void }) {
  const providers = useApi<Provider[]>("/api/labeling/providers");
  const [key, setKey] = useState("");
  const [checkpoint, setCheckpoint] = useState("");
  const [rows, setRows] = useState<MapRow[]>([]);
  const [conf, setConf] = useState(0.25);
  const [iou, setIou] = useState(0.5);
  const [batch, setBatch] = useState(8);
  const [device, setDevice] = useState("auto");
  const [scope, setScope] = useState("unreviewed");
  const [limit, setLimit] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const provider = providers.data?.find((p) => p.key === key);
  const ck = provider?.checkpoints.find((c) => c.id === checkpoint);
  const modelClasses = ck?.classes ?? provider?.classes ?? [];
  const open = provider?.vocabulary === "open";

  useEffect(() => {  // first available provider by default
    if (!key && providers.data) { const p = providers.data.find((x) => x.available); if (p) setKey(p.key); }
  }, [providers.data]);  // eslint-disable-line
  useEffect(() => {
    if (!provider) return;
    setCheckpoint(provider.checkpoints[0]?.id ?? "");
    setConf(provider.key === "owl" ? 0.15 : provider.vocabulary === "open" ? 0.3 : 0.25);
    setBatch(provider.vocabulary === "open" ? 2 : 8);
  }, [provider?.key]);  // eslint-disable-line
  useEffect(() => {  // propose a mapping: project classes the model knows, or one prompt per project class
    if (!provider) return;
    if (open) setRows(project.classes.length ? project.classes.map((c) => ({ source: c, target: c })) : [{ source: "", target: "" }]);
    else {
      const known = new Map(modelClasses.map((c) => [c.toLowerCase(), c]));
      const hits = project.classes.filter((c) => known.has(c.toLowerCase())).map((c) => ({ source: known.get(c.toLowerCase())!, target: c }));
      setRows(hits.length ? hits : [{ source: "", target: "" }]);
    }
  }, [provider?.key, checkpoint, project.classes.join("|")]);  // eslint-disable-line

  const setRow = (i: number, patch: Partial<MapRow>) => setRows((r) => r.map((x, k) => (k === i ? { ...x, ...patch } : x)));
  const start = async () => {
    const classes = rows.map((r) => ({ source: r.source.trim(), target: (r.target || r.source).trim() })).filter((r) => r.source && r.target);
    if (!classes.length) { setError(open ? "Add at least one text prompt" : "Choose at least one model class"); return; }
    setBusy(true); setError(null);
    try {
      await api(`/api/labeling/projects/${project.id}/autolabel`, { json: {
        provider: key, checkpoint, classes, conf, iou, batch_size: batch, device, scope, limit: limit ? Number(limit) : null } });
      onStarted();
    } catch (e: any) { setError(e.message); } finally { setBusy(false); }
  };
  return (
    <Panel title="Run a model">
      <Loading error={providers.error} loading={providers.loading}>
        <Box sx={{ display: "grid", gap: 1.5 }}>
          <Cols min={200} gap={1.5}>
            <TextField select label="Model" value={key} onChange={(e) => setKey(e.target.value)}>
              {providers.data?.map((p) => (
                <MenuItem key={p.key} value={p.key} disabled={!p.available}>
                  {p.display_name}{p.vocabulary === "open" ? " · text prompts" : ""}{!p.available ? " · not available" : ""}
                </MenuItem>
              ))}
            </TextField>
            <TextField select label="Checkpoint" value={provider?.checkpoints.some((c) => c.id === checkpoint) ? checkpoint : ""} onChange={(e) => setCheckpoint(e.target.value)}>
              {provider?.checkpoints.map((c) => <MenuItem key={c.id} value={c.id}>{c.label}</MenuItem>)}
            </TextField>
          </Cols>
          {provider && <Typography variant="caption" color="text.secondary">{provider.notes} Weights: {provider.weights_source}. Licence: {provider.license}.</Typography>}
          {providers.data?.filter((p) => !p.available).map((p) => <Typography key={p.key} variant="caption" color="text.secondary">{p.display_name}: {p.unavailable_reason}</Typography>)}
          <Box>
            <Typography variant="body2" sx={{ fontWeight: 600, mb: 0.5 }}>{open ? "Text prompts → project class" : "Model class → project class"}</Typography>
            {rows.map((r, i) => (
              <Box key={i} sx={{ display: "flex", gap: 1, mb: 1, alignItems: "center" }}>
                {open ? (
                  <TextField label="Prompt" placeholder="e.g. hard hat" value={r.source} onChange={(e) => setRow(i, { source: e.target.value })} sx={{ flex: 1 }} />
                ) : (
                  <Autocomplete size="small" options={modelClasses} value={r.source || null} sx={{ flex: 1 }}
                    onChange={(_, v) => setRow(i, { source: v ?? "", target: r.target || v || "" })}
                    renderInput={(p) => <TextField {...p} label="Model class" />} />
                )}
                <Typography color="text.secondary">→</Typography>
                <Autocomplete size="small" freeSolo options={project.classes} value={r.target} sx={{ flex: 1 }}
                  onInputChange={(_, v) => setRow(i, { target: v })}
                  renderInput={(p) => <TextField {...p} label="Project class" />} />
                <IconButton size="small" onClick={() => setRows((x) => x.filter((_, k) => k !== i))} disabled={rows.length === 1}><DeleteIcon fontSize="small" /></IconButton>
              </Box>
            ))}
            <Button onClick={() => setRows((r) => [...r, { source: "", target: "" }])}>Add class</Button>
            <Typography variant="caption" color="text.secondary" sx={{ ml: 1 }}>A project class that does not exist yet is created. Several model classes may map to one project class.</Typography>
          </Box>
          <Cols min={130} gap={1.5}>
            <TextField label="Confidence ≥" type="number" value={conf} onChange={(e) => setConf(Number(e.target.value))} slotProps={{ htmlInput: { step: 0.05, min: 0.01, max: 0.99 } }} />
            <TextField label="NMS IoU" type="number" value={iou} onChange={(e) => setIou(Number(e.target.value))} slotProps={{ htmlInput: { step: 0.05, min: 0.05, max: 0.95 } }} />
            <TextField label="Batch size" type="number" value={batch} onChange={(e) => setBatch(Number(e.target.value))} slotProps={{ htmlInput: { min: 1, max: 64 } }} />
            <TextField select label="Device" value={device} onChange={(e) => setDevice(e.target.value)}>
              <MenuItem value="auto">auto</MenuItem><MenuItem value="cuda">CUDA</MenuItem><MenuItem value="cpu">CPU</MenuItem>
            </TextField>
            <TextField select label="Images" value={scope} onChange={(e) => setScope(e.target.value)}>
              <MenuItem value="unreviewed">not yet reviewed</MenuItem><MenuItem value="without_boxes">without boxes</MenuItem><MenuItem value="all">all</MenuItem>
            </TextField>
            <TextField label="Limit (optional)" type="number" value={limit} onChange={(e) => setLimit(e.target.value)} slotProps={{ htmlInput: { min: 1 } }} />
          </Cols>
          {error && <Alert severity="error">{error}</Alert>}
          <Box sx={{ display: "flex", gap: 1, alignItems: "center" }}>
            <Button variant="contained" onClick={start} disabled={busy || !provider?.available || !checkpoint} sx={{ whiteSpace: "nowrap", flexShrink: 0 }}>Start auto-labeling</Button>
            <Typography variant="caption" color="text.secondary">
              Boxes a person has already reviewed are never changed. A second model adds its own boxes and records agreement on the ones it also finds.
            </Typography>
          </Box>
        </Box>
      </Loading>
    </Panel>
  );
}

function Jobs({ project, tick }: { project: LabelProject; tick: number }) {
  const jobs = useApi<AutoJob[]>(`/api/labeling/projects/${project.id}/jobs`, 1500);
  useEffect(() => { jobs.reload(); }, [tick]);  // eslint-disable-line
  const act = async (j: AutoJob, a: "stop" | "resume") => { try { await api(`/api/labeling/jobs/${j.id}/${a}`, { method: "POST" }); jobs.reload(); } catch (e: any) { alert(e.message); } };
  return (
    <Panel title="Model runs">
      {jobs.data?.length ? (
        <Box sx={{ overflowX: "auto" }}>
          <Table size="small">
            <TableHead><TableRow><TableCell>Model</TableCell><TableCell>Status</TableCell><TableCell sx={{ minWidth: 170 }}>Progress</TableCell>
              <TableCell align="right">New boxes</TableCell><TableCell align="right">Images/s</TableCell><TableCell align="right">Failed</TableCell><TableCell>Settings</TableCell><TableCell /></TableRow></TableHead>
            <TableBody>
              {jobs.data.map((j) => (
                <TableRow key={j.id}>
                  <TableCell sx={mono}>{j.model}</TableCell>
                  <TableCell><StatusChip status={j.status} /></TableCell>
                  <TableCell>
                    <LinearProgress variant="determinate" value={j.progress * 100} sx={{ height: 6, borderRadius: 3 }} color={j.status === "failed" ? "error" : "primary"} />
                    <Typography variant="caption" color="text.secondary">{fmt.int(j.processed)} / {fmt.int(j.total)} images</Typography>
                  </TableCell>
                  <TableCell align="right">{fmt.int(j.num_boxes)}</TableCell>
                  <TableCell align="right">{j.info?.images_per_second ?? "–"}</TableCell>
                  <TableCell align="right">
                    {j.num_failed ? <Tooltip title={<Box sx={mono}>{j.failed.slice(0, 10).map((f) => <div key={f.path}>{f.path}: {f.error}</div>)}</Box>}><Chip size="small" color="warning" label={j.num_failed} /></Tooltip> : 0}
                  </TableCell>
                  <TableCell><Typography variant="caption" color="text.secondary">conf {j.params.conf} · iou {j.params.iou} · {j.info?.runtime?.device ?? j.params.device} · {j.params.scope}</Typography></TableCell>
                  <TableCell align="right">
                    {(j.status === "running" || j.status === "queued") && <Button color="warning" onClick={() => act(j, "stop")}>Stop</Button>}
                    {(j.status === "stopped" || j.status === "failed") && <Button onClick={() => act(j, "resume")}>Resume</Button>}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
          {jobs.data.filter((j) => j.error).slice(0, 1).map((j) => <Alert key={j.id} severity="error" sx={{ mt: 1 }}><span style={{ whiteSpace: "pre-wrap", ...mono }}>{j.error}</span></Alert>)}
        </Box>
      ) : <Empty>No model has been run on this project yet.</Empty>}
    </Panel>
  );
}

function Compare({ project, tick }: { project: LabelProject; tick: number }) {
  const cmp = useApi<{ models: any[]; imported_labels: { total: number; confirmed_by_a_model: number }; note: string }>(`/api/labeling/projects/${project.id}/compare`);
  useEffect(() => { cmp.reload(); }, [tick, project.annotations.AUTO_GENERATED, project.annotations.APPROVED, project.annotations.REJECTED]);  // eslint-disable-line
  if (!cmp.data?.models.length) return null;
  const il = cmp.data.imported_labels;
  return (
    <Panel title="Model comparison">
      <Box sx={{ overflowX: "auto" }}>
        <Table size="small">
          <TableHead><TableRow><TableCell>Model</TableCell><TableCell align="right">Boxes it added</TableCell><TableCell align="right">…also found by another model</TableCell>
            <TableCell align="right">Existing boxes it confirmed</TableCell><TableCell align="right">Mean confidence</TableCell>
            <TableCell align="right">Accepted by reviewer</TableCell><TableCell align="right">Rejected by reviewer</TableCell></TableRow></TableHead>
          <TableBody>
            {cmp.data.models.map((m) => (
              <TableRow key={m.model}><TableCell sx={mono}>{m.model}</TableCell><TableCell align="right">{fmt.int(m.proposed)}</TableCell>
                <TableCell align="right">{fmt.int(m.confirmed_by_other)}</TableCell><TableCell align="right">{fmt.int(m.confirms_others)}</TableCell>
                <TableCell align="right">{fmt.num(m.mean_confidence, 3)}</TableCell><TableCell align="right">{fmt.int(m.approved)}</TableCell><TableCell align="right">{fmt.int(m.rejected)}</TableCell></TableRow>
            ))}
          </TableBody>
        </Table>
      </Box>
      {il.total > 0 && <Typography variant="body2" sx={{ mt: 1 }}>Imported labels: {fmt.int(il.confirmed_by_a_model)} of {fmt.int(il.total)} were also found by a model.</Typography>}
      <Typography variant="caption" color="text.secondary">{cmp.data.note}</Typography>
    </Panel>
  );
}

function Bulk({ project, onDone }: { project: LabelProject; onDone: () => void }) {
  const [action, setAction] = useState("REJECTED");
  const [model, setModel] = useState("");
  const [cls, setCls] = useState("");
  const [min, setMin] = useState("");
  const [max, setMax] = useState("0.3");
  const [msg, setMsg] = useState<string | null>(null);
  const run = async () => {
    const what = `${action === "APPROVED" ? "Approve" : "Reject"} every undecided model box${model ? ` from ${model}` : ""}${cls !== "" ? ` of class ${project.classes[Number(cls)]}` : ""}` +
      `${min ? ` with confidence ≥ ${min}` : ""}${max ? ` with confidence ≤ ${max}` : ""}?`;
    if (!confirm(what)) return;
    try {
      const r = await api<{ changed: number; images: number }>(`/api/labeling/projects/${project.id}/annotations/bulk`, { json: {
        action, model: model || null, class_index: cls === "" ? null : Number(cls),
        min_confidence: min ? Number(min) : null, max_confidence: max ? Number(max) : null } });
      setMsg(`${r.changed} boxes on ${r.images} images set to ${action}. Each change is in the audit log.`); onDone();
    } catch (e: any) { setMsg(e.message); }
  };
  return (
    <Panel title="Decide many boxes at once">
      <Cols min={140} gap={1.5}>
        <TextField select label="Action" value={action} onChange={(e) => { setAction(e.target.value); if (e.target.value === "APPROVED") { setMin("0.9"); setMax(""); } else { setMin(""); setMax("0.3"); } }}>
          <MenuItem value="REJECTED">Reject</MenuItem><MenuItem value="APPROVED">Approve</MenuItem>
        </TextField>
        <TextField select label="Model" value={model} onChange={(e) => setModel(e.target.value)} {...ANY}>
          <MenuItem value="">any model</MenuItem>{project.models?.map((m) => <MenuItem key={m.model} value={m.model}>{m.model}</MenuItem>)}
        </TextField>
        <TextField select label="Class" value={cls} onChange={(e) => setCls(e.target.value)} {...ANY}>
          <MenuItem value="">any class</MenuItem>{project.classes.map((c, i) => <MenuItem key={c} value={String(i)}>{c}</MenuItem>)}
        </TextField>
        <TextField label="Confidence ≥" type="number" value={min} onChange={(e) => setMin(e.target.value)} slotProps={{ htmlInput: { step: 0.05, min: 0, max: 1 } }} />
        <TextField label="Confidence ≤" type="number" value={max} onChange={(e) => setMax(e.target.value)} slotProps={{ htmlInput: { step: 0.05, min: 0, max: 1 } }} />
      </Cols>
      <Box sx={{ mt: 1.5, display: "flex", gap: 1, alignItems: "center", flexWrap: "wrap" }}>
        <Button variant="outlined" onClick={run} disabled={!project.annotations.AUTO_GENERATED}>Apply to {fmt.int(project.annotations.AUTO_GENERATED)} undecided model boxes (filtered)</Button>
        <Typography variant="caption" color="text.secondary">Only boxes still marked AUTO_GENERATED on unreviewed images are touched. Approving a box does not approve its image.</Typography>
      </Box>
      {msg && <Alert severity="info" sx={{ mt: 1 }} onClose={() => setMsg(null)}>{msg}</Alert>}
    </Panel>
  );
}

function ExportPanel({ project }: { project: LabelProject }) {
  const exports = useApi<LabelExport[]>(`/api/labeling/projects/${project.id}/exports`);
  const [train, setTrain] = useState(0.8);
  const [val, setVal] = useState(0.2);
  const [test, setTest] = useState(0);
  const [unreviewed, setUnreviewed] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = async () => {
    try { await api(`/api/labeling/projects/${project.id}/export`, { json: { train, val, test, include_unreviewed: unreviewed } }); setError(null); exports.reload(); }
    catch (e: any) { setError(e.message); }
  };
  const n = project.images.approved + (unreviewed ? project.images.unreviewed : 0);
  return (
    <Panel title="Export as YOLO dataset">
      <Cols min={110} gap={1.5}>
        {([["Train", train, setTrain], ["Val", val, setVal], ["Test", test, setTest]] as const).map(([l, v, s]) => (
          <TextField key={l} label={l} type="number" value={v} onChange={(e) => s(Number(e.target.value))} slotProps={{ htmlInput: { step: 0.05, min: 0, max: 1 } }} />
        ))}
      </Cols>
      <FormControlLabel control={<Checkbox checked={unreviewed} onChange={(e) => setUnreviewed(e.target.checked)} />}
        label="Also include images that have not been reviewed (their unchecked boxes go in as they are)" />
      <Box sx={{ display: "flex", gap: 1, alignItems: "center", flexWrap: "wrap" }}>
        <Button variant="contained" onClick={run} disabled={n === 0}>Export {fmt.int(n)} images</Button>
        <Typography variant="caption" color="text.secondary">Each export is a new numbered dataset; earlier exports are never rewritten. An approved image without boxes is exported as a background image.</Typography>
      </Box>
      {error && <Alert severity="error" sx={{ mt: 1 }}>{error}</Alert>}
      {exports.data && exports.data.length > 0 && (
        <Table size="small" sx={{ mt: 1.5 }}>
          <TableHead><TableRow><TableCell>Export</TableCell><TableCell>Dataset</TableCell><TableCell align="right">Images</TableCell><TableCell align="right">Boxes</TableCell><TableCell>Split</TableCell><TableCell /></TableRow></TableHead>
          <TableBody>
            {exports.data.map((e) => (
              <TableRow key={e.id}>
                <TableCell>v{e.number} · {fmt.date(e.created_at)}</TableCell>
                <TableCell>{e.dataset_id ? <Link component={RouterLink} to={`/datasets/${e.dataset_id}`}>{e.options.dataset_name}</Link> : e.options.dataset_name}</TableCell>
                <TableCell align="right">{fmt.int(e.counts.images)}</TableCell><TableCell align="right">{fmt.int(e.counts.boxes)}</TableCell>
                <TableCell>{e.counts.train}/{e.counts.val}/{e.counts.test}</TableCell>
                <TableCell align="right"><Button component="a" href={`/api/labeling/exports/${e.id}/download`}>Download ZIP</Button></TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      )}
    </Panel>
  );
}

export function ProjectDetail() {
  const { id } = useParams();
  const { data: p, error, loading, reload } = useApi<LabelProject>(`/api/labeling/projects/${id}`, 3000);
  const [tick, setTick] = useState(0);
  const [newClass, setNewClass] = useState("");
  const boxes = useMemo(() => (p ? Object.entries(p.annotations).filter(([k]) => k !== "REJECTED").reduce((a, [, v]) => a + v, 0) : 0), [p]);
  const addClass = async () => {
    try { await api(`/api/labeling/projects/${id}`, { method: "PATCH", json: { add_classes: newClass.split(",").map((c) => c.trim()).filter(Boolean) } }); setNewClass(""); reload(); }
    catch (e: any) { alert(e.message); }
  };
  return (
    <Page title={p?.name ?? "Label project"} subtitle={p ? `Images from dataset “${p.dataset}”` : undefined}
      actions={p && <><Button component={RouterLink} to="/labeling">All projects</Button><Button variant="contained" component={RouterLink} to={`/qa/${p.id}`}>Open review queue</Button></>}>
      <Loading error={error} loading={loading && !p}>
        {p && (
          <Box sx={{ display: "grid", gap: 2 }}>
            <Cols min={150}>
              <Stat label="Images" value={fmt.int(p.images.total)} hint={`${fmt.int(p.images.unreviewed)} to review`} />
              <Stat label="Approved images" value={fmt.int(p.images.approved)} color="success.main" hint={p.images.rejected ? `${p.images.rejected} rejected` : undefined} />
              <Stat label="Boxes" value={fmt.int(boxes)} hint={`${fmt.int(p.annotations.REJECTED)} rejected`} />
              <Stat label="Auto-generated" value={fmt.int(p.annotations.AUTO_GENERATED)} hint="not yet decided" color={p.annotations.AUTO_GENERATED ? "warning.main" : undefined} />
              <Stat label="Imported" value={fmt.int(p.annotations.IMPORTED)} hint="from the dataset, unchecked" />
              <Stat label="Human reviewed" value={fmt.int(p.annotations.HUMAN_REVIEWED + p.annotations.APPROVED)} hint="edited or approved" color="primary.main" />
            </Cols>
            <Cols min={420}>
              <RunModel project={p} onStarted={() => setTick((t) => t + 1)} />
              <Box sx={{ display: "grid", gap: 2, alignContent: "start" }}>
                <Panel title="Classes">
                  <Box sx={{ display: "flex", gap: 0.75, flexWrap: "wrap", mb: 1.5 }}>
                    {p.per_class?.map((c) => <Chip key={c.class} size="small" variant="outlined" label={`${c.index} · ${c.class} · ${fmt.int(c.count)}`} />)}
                    {!p.classes.length && <Typography variant="body2" color="text.secondary">No classes yet.</Typography>}
                  </Box>
                  <Box sx={{ display: "flex", gap: 1 }}>
                    <TextField label="Add classes (comma separated)" value={newClass} onChange={(e) => setNewClass(e.target.value)} sx={{ flex: 1 }} />
                    <Button variant="outlined" onClick={addClass} disabled={!newClass.trim()}>Add</Button>
                  </Box>
                  <Typography variant="caption" color="text.secondary">Classes are append-only so that an index never changes its meaning between exports.</Typography>
                </Panel>
                <Panel title="Review suggestions" actions={<Button component={RouterLink} to={`/qa/${p.id}`}>Review by priority</Button>}>
                  {p.flags?.length ? p.flags.map((f) => (
                    <Box key={f.flag} sx={{ display: "flex", gap: 1, alignItems: "baseline", mb: 0.5 }}>
                      <Link component={RouterLink} to={`/qa/${p.id}?flag=${f.flag}`} sx={{ minWidth: 190 }}>{f.flag.replace(/_/g, " ")}</Link>
                      <Typography sx={{ fontVariantNumeric: "tabular-nums", minWidth: 60 }}>{fmt.int(f.count)} images</Typography>
                      <Typography variant="caption" color="text.secondary">{f.help}</Typography>
                    </Box>
                  )) : <Empty>Nothing flagged. Flags appear after a model has run.</Empty>}
                  <Typography variant="caption" color="text.secondary">These are suggestions of where to look first, not verdicts: a disagreement between models is not by itself a labelling error.</Typography>
                </Panel>
              </Box>
            </Cols>
            <Jobs project={p} tick={tick} />
            <Compare project={p} tick={tick} />
            <Cols min={420}>
              <Bulk project={p} onDone={reload} />
              <ExportPanel project={p} />
            </Cols>
          </Box>
        )}
      </Loading>
    </Page>
  );
}
