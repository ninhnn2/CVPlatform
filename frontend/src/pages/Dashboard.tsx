import { Link as RouterLink } from "react-router-dom";
import { Box, Button, LinearProgress, Link, Table, TableBody, TableCell, TableHead, TableRow } from "@mui/material";
import { Cols, Empty, Loading, Meter, Page, Panel, Stat, StatusChip } from "../components/common";
import { MetricChart } from "../components/charts";
import { useApi, useSystem } from "../hooks";
import { fmt } from "../services/api";
import type { Summary } from "../types";

export default function Dashboard() {
  const { data, error, loading } = useApi<Summary>("/api/system/summary", 3000);
  const { current: sys, history } = useSystem();
  const gpu = sys?.gpu.gpus[0];
  const t0 = history[0]?.t ?? 0;
  return (
    <Page title="Dashboard" subtitle="Datasets, experiments and hardware at a glance"
      actions={<Button variant="contained" component={RouterLink} to="/train">New experiment</Button>}>
      <Loading error={error} loading={loading && !data}>
        {data && (
          <Box sx={{ display: "grid", gap: 2 }}>
            <Cols min={150}>
              <Stat label="Datasets" value={data.datasets} />
              <Stat label="Architectures" value={data.architectures} hint={`${data.registered_models} registered models`} />
              <Stat label="Experiments" value={data.experiments} />
              <Stat label="Running" value={data.jobs.running + data.jobs.stopping} color="info.main" hint={`${data.jobs.queued} queued`} />
              <Stat label="Completed" value={data.jobs.completed} color="success.main" hint={`${data.jobs.stopped} stopped`} />
              <Stat label="Failed" value={data.jobs.failed} color={data.jobs.failed ? "error.main" : undefined} />
            </Cols>
            <Cols min={360}>
              <Panel title="System resources">
                <Box sx={{ display: "grid", gap: 1.5 }}>
                  <Meter label={gpu ? `GPU utilization · ${gpu.name}` : "GPU utilization"} percent={gpu ? gpu.utilization : null}
                    detail={gpu?.temperature_c != null ? `${gpu.temperature_c} °C` : sys && !gpu ? "no NVIDIA GPU visible" : undefined} />
                  <Meter label="GPU memory" percent={gpu ? (gpu.memory_used_mb / gpu.memory_total_mb) * 100 : null}
                    detail={gpu ? `${fmt.int(gpu.memory_used_mb)} / ${fmt.int(gpu.memory_total_mb)} MB` : undefined} />
                  <Meter label={`CPU${sys ? ` · ${sys.cpu_count} threads` : ""}`} percent={sys?.cpu_percent ?? null} />
                  <Meter label="RAM" percent={sys?.ram_percent ?? null} detail={sys ? `${(sys.ram_used_mb / 1024).toFixed(1)} / ${(sys.ram_total_mb / 1024).toFixed(1)} GB` : undefined} />
                  <Meter label="Storage (disk holding platform data)" percent={sys?.disk_percent ?? null} detail={sys ? `${sys.disk_used_gb} / ${sys.disk_total_gb} GB` : undefined} />
                </Box>
              </Panel>
              <Panel title="Live utilization (last 2 min)">
                <MetricChart height={230} xKey="s" xLabel="seconds" yDomain={[0, 100]}
                  data={history.map((h) => ({ s: Math.round((h.t - t0) / 1000), gpu: h.gpu, gpuMem: +h.gpuMem.toFixed(1), cpu: h.cpu }))}
                  series={[{ key: "gpu", label: "GPU %" }, { key: "gpuMem", label: "GPU memory %" }, { key: "cpu", label: "CPU %" }]} />
              </Panel>
            </Cols>
            <Panel title="Recent training activity" actions={<Button component={RouterLink} to="/experiments">All experiments</Button>}>
              {data.recent.length === 0 ? <Empty>No training jobs yet. Import a dataset, then start an experiment.</Empty> : (
                <Box sx={{ overflowX: "auto" }}>
                  <Table size="small">
                    <TableHead><TableRow>
                      <TableCell>Experiment</TableCell><TableCell>Status</TableCell><TableCell>Model</TableCell><TableCell>Dataset</TableCell>
                      <TableCell sx={{ minWidth: 150 }}>Progress</TableCell><TableCell align="right">Best val acc</TableCell><TableCell>Created</TableCell>
                    </TableRow></TableHead>
                    <TableBody>
                      {data.recent.map((j) => (
                        <TableRow key={j.id} hover>
                          <TableCell><Link component={RouterLink} to={`/jobs/${j.id}`}>{j.name}</Link></TableCell>
                          <TableCell><StatusChip status={j.status} /></TableCell>
                          <TableCell>{j.architecture_display}</TableCell>
                          <TableCell>{j.dataset}</TableCell>
                          <TableCell>
                            <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
                              <LinearProgress variant="determinate" value={j.progress * 100} sx={{ flex: 1, height: 6, borderRadius: 3 }}
                                color={j.status === "failed" ? "error" : j.status === "completed" ? "success" : "primary"} />
                              <span>{j.current_epoch}/{j.total_epochs}</span>
                            </Box>
                          </TableCell>
                          <TableCell align="right">{fmt.pct(j.best_metrics?.val_accuracy)}</TableCell>
                          <TableCell>{fmt.date(j.created_at)}</TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </Box>
              )}
            </Panel>
          </Box>
        )}
      </Loading>
    </Page>
  );
}
