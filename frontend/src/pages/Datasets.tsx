import { useState } from "react";
import { Link as RouterLink } from "react-router-dom";
import {
  Alert, Box, Button, Dialog, DialogActions, DialogContent, DialogTitle, IconButton, LinearProgress, Link, Table, TableBody,
  TableCell, TableHead, TableRow, TextField, Tooltip, Typography,
} from "@mui/material";
import DeleteIcon from "@mui/icons-material/DeleteOutlined";
import { Empty, Loading, Page, Panel, StatusChip } from "../components/common";
import { useApi } from "../hooks";
import { api, fmt } from "../services/api";
import type { Dataset } from "../types";

function AddDialog({ mode, onClose, onDone }: { mode: "upload" | "import"; onClose: () => void; onDone: () => void }) {
  const [name, setName] = useState("");
  const [description, setDescription] = useState("");
  const [path, setPath] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const roots = useApi<string[]>(mode === "import" ? "/api/datasets/import-roots" : null);

  const submit = async () => {
    setBusy(true); setError(null);
    try {
      if (mode === "upload") {
        const form = new FormData();
        form.append("name", name); form.append("description", description); form.append("file", file!);
        await api("/api/datasets/upload", { method: "POST", body: form });
      } else {
        await api("/api/datasets/import", { json: { name, description, path } });
      }
      onDone();
    } catch (e: any) { setError(e.message); } finally { setBusy(false); }
  };
  const ready = name.trim() && (mode === "upload" ? file : path.trim());
  return (
    <Dialog open onClose={busy ? undefined : onClose} fullWidth maxWidth="sm">
      <DialogTitle>{mode === "upload" ? "Upload dataset (ZIP)" : "Import local directory"}</DialogTitle>
      <DialogContent sx={{ display: "grid", gap: 2, pt: "8px !important" }}>
        <Typography variant="body2" color="text.secondary">
          Supported layouts: class folders (<code>cat/…, dog/…</code>), ImageFolder with <code>train/ val/ test/</code>,
          COCO JSON, YOLO <code>images/ labels/</code>, or a plain folder of images (to be labelled). The original files are never modified.
        </Typography>
        <TextField label="Name" value={name} onChange={(e) => setName(e.target.value)} autoFocus required />
        <TextField label="Description" value={description} onChange={(e) => setDescription(e.target.value)} multiline minRows={2} />
        {mode === "upload" ? (
          <Box sx={{ display: "flex", alignItems: "center", gap: 2 }}>
            <Button variant="outlined" component="label">Choose ZIP<input hidden type="file" accept=".zip" onChange={(e) => setFile(e.target.files?.[0] ?? null)} /></Button>
            <Typography variant="body2" noWrap>{file ? `${file.name} · ${fmt.bytes(file.size)}` : "no file selected"}</Typography>
          </Box>
        ) : (
          <TextField label="Directory on the server" value={path} onChange={(e) => setPath(e.target.value)} required
            placeholder={roots.data?.[0] ? `${roots.data[0]}/my-dataset` : ""}
            helperText={roots.data ? `Allowed roots: ${roots.data.join(", ")}` : " "} />
        )}
        {busy && <LinearProgress />}
        {error && <Alert severity="error">{error}</Alert>}
      </DialogContent>
      <DialogActions>
        <Button onClick={onClose} disabled={busy}>Cancel</Button>
        <Button variant="contained" onClick={submit} disabled={!ready || busy}>{mode === "upload" ? "Upload" : "Import"}</Button>
      </DialogActions>
    </Dialog>
  );
}

export default function Datasets() {
  const { data, error, loading, reload } = useApi<Dataset[]>("/api/datasets", 3000);
  const [dialog, setDialog] = useState<"upload" | "import" | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const remove = async (d: Dataset) => {
    if (!confirm(`Delete dataset "${d.name}"?${d.source_type === "local" ? " (the imported folder itself is kept)" : ""}`)) return;
    try { await api(`/api/datasets/${d.id}`, { method: "DELETE" }); setActionError(null); reload(); }
    catch (e: any) { setActionError(e.message); }
  };
  return (
    <Page title="Datasets" subtitle="Upload, validate, version and browse computer-vision datasets"
      actions={<>
        <Button variant="outlined" onClick={() => setDialog("import")}>Import local directory</Button>
        <Button variant="contained" onClick={() => setDialog("upload")}>Upload ZIP</Button>
      </>}>
      {actionError && <Alert severity="error" sx={{ mb: 2 }} onClose={() => setActionError(null)}>{actionError}</Alert>}
      <Panel>
        <Loading error={error} loading={loading && !data}>
          {data?.length === 0 ? <Empty>No datasets yet.</Empty> : (
            <Box sx={{ overflowX: "auto" }}>
              <Table size="small">
                <TableHead><TableRow>
                  <TableCell>Name</TableCell><TableCell>Status</TableCell><TableCell>Format</TableCell><TableCell>Task</TableCell>
                  <TableCell align="right">Images</TableCell><TableCell align="right">Classes</TableCell><TableCell align="right">Versions</TableCell>
                  <TableCell align="right">Size</TableCell><TableCell align="right">Issues</TableCell><TableCell>Created</TableCell><TableCell />
                </TableRow></TableHead>
                <TableBody>
                  {data?.map((d) => (
                    <TableRow key={d.id} hover>
                      <TableCell><Link component={RouterLink} to={`/datasets/${d.id}`}>{d.name}</Link></TableCell>
                      <TableCell><Tooltip title={d.error ?? ""}><span><StatusChip status={d.status} /></span></Tooltip></TableCell>
                      <TableCell>{d.format ?? "–"}</TableCell><TableCell>{d.task ?? "–"}</TableCell>
                      <TableCell align="right">{fmt.int(d.num_images)}</TableCell><TableCell align="right">{d.num_classes}</TableCell>
                      <TableCell align="right">{d.num_versions}</TableCell><TableCell align="right">{fmt.bytes(d.total_bytes)}</TableCell>
                      <TableCell align="right">{d.status === "ready" ? `${d.num_corrupt} corrupt · ${d.num_duplicates} dup` : "–"}</TableCell>
                      <TableCell>{fmt.date(d.created_at)}</TableCell>
                      <TableCell align="right"><IconButton size="small" aria-label="delete" onClick={() => remove(d)}><DeleteIcon fontSize="small" /></IconButton></TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </Box>
          )}
        </Loading>
      </Panel>
      {dialog && <AddDialog mode={dialog} onClose={() => setDialog(null)} onDone={() => { setDialog(null); reload(); }} />}
    </Page>
  );
}
