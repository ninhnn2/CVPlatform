import { useState } from "react";
import { Link as RouterLink, useNavigate } from "react-router-dom";
import { Box, Button, Checkbox, Link, MenuItem, Table, TableBody, TableCell, TableHead, TableRow, TextField } from "@mui/material";
import { ANY, Empty, Loading, Page, Panel, StatusChip } from "../components/common";
import { useApi } from "../hooks";
import { fmt } from "../services/api";
import type { Job } from "../types";

export default function Experiments() {
  const { data, error, loading } = useApi<Job[]>("/api/experiments", 4000);
  const [selected, setSelected] = useState<string[]>([]);
  const [status, setStatus] = useState("");
  const [query, setQuery] = useState("");
  const navigate = useNavigate();
  const rows = (data ?? []).filter((e) => (!status || e.status === status) &&
    (!query || `${e.name} ${e.architecture} ${e.dataset}`.toLowerCase().includes(query.toLowerCase())));
  const toggle = (id: string) => setSelected((s) => (s.includes(id) ? s.filter((x) => x !== id) : [...s, id]));
  return (
    <Page title="Experiment history" subtitle="Every run with its configuration, dataset version and results"
      actions={<Button variant="contained" disabled={selected.length < 2 || selected.length > 8} onClick={() => navigate(`/compare?ids=${selected.join(",")}`)}>
        Compare{selected.length ? ` (${selected.length})` : ""}</Button>}>
      <Panel>
        <Box sx={{ display: "flex", gap: 1.5, mb: 2, flexWrap: "wrap" }}>
          <TextField label="Search" value={query} onChange={(e) => setQuery(e.target.value)} sx={{ minWidth: 220 }} />
          <TextField select {...ANY} label="Status" value={status} onChange={(e) => setStatus(e.target.value)} sx={{ minWidth: 140 }}>
            <MenuItem value="">all</MenuItem>
            {["queued", "running", "completed", "stopped", "failed"].map((s) => <MenuItem key={s} value={s}>{s}</MenuItem>)}
          </TextField>
        </Box>
        <Loading error={error} loading={loading && !data}>
          {rows.length === 0 ? <Empty>No experiments match.</Empty> : (
            <Box sx={{ overflowX: "auto" }}>
              <Table size="small">
                <TableHead><TableRow>
                  <TableCell padding="checkbox" /><TableCell>Experiment</TableCell><TableCell>Status</TableCell><TableCell>Model</TableCell>
                  <TableCell>Dataset</TableCell><TableCell align="right">Epochs</TableCell><TableCell align="right">Best val acc</TableCell>
                  <TableCell align="right">Val F1</TableCell><TableCell align="right">Val loss</TableCell><TableCell align="right">Duration</TableCell><TableCell>Created</TableCell>
                </TableRow></TableHead>
                <TableBody>
                  {rows.map((e) => (
                    <TableRow key={e.id} hover selected={selected.includes(e.id)}>
                      <TableCell padding="checkbox"><Checkbox size="small" checked={selected.includes(e.id)} onChange={() => toggle(e.id)} /></TableCell>
                      <TableCell><Link component={RouterLink} to={`/jobs/${e.job_id}`}>{e.name}</Link></TableCell>
                      <TableCell><StatusChip status={e.status} /></TableCell>
                      <TableCell>{e.architecture_display}</TableCell><TableCell>{e.dataset}</TableCell>
                      <TableCell align="right">{e.current_epoch}/{e.total_epochs}</TableCell>
                      <TableCell align="right">{fmt.pct(e.best_metrics?.val_accuracy, 2)}</TableCell>
                      <TableCell align="right">{fmt.pct(e.best_metrics?.val_f1, 2)}</TableCell>
                      <TableCell align="right">{fmt.num(e.best_metrics?.val_loss)}</TableCell>
                      <TableCell align="right">{fmt.duration(e.duration_s || null)}</TableCell>
                      <TableCell>{fmt.date(e.created_at)}</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </Box>
          )}
        </Loading>
      </Panel>
    </Page>
  );
}
