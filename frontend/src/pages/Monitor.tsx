import { Link as RouterLink } from "react-router-dom";
import { Box, Button, LinearProgress, Link, Table, TableBody, TableCell, TableHead, TableRow } from "@mui/material";
import { Cols, Empty, Loading, Meter, Page, Panel, StatusChip } from "../components/common";
import { MetricChart } from "../components/charts";
import { useApi, useSystem } from "../hooks";
import { fmt } from "../services/api";
import type { Job } from "../types";

const ACTIVE = ["queued", "running", "stopping"];

function JobTable({ jobs }: { jobs: Job[] }) {
  return (
    <Box sx={{ overflowX: "auto" }}>
      <Table size="small">
        <TableHead><TableRow>
          <TableCell>Experiment</TableCell><TableCell>Status</TableCell><TableCell>Model</TableCell><TableCell>Dataset</TableCell>
          <TableCell sx={{ minWidth: 180 }}>Progress</TableCell><TableCell align="right">Best val acc</TableCell><TableCell align="right">Duration</TableCell>
        </TableRow></TableHead>
        <TableBody>
          {jobs.map((j) => (
            <TableRow key={j.id} hover>
              <TableCell><Link component={RouterLink} to={`/jobs/${j.id}`}>{j.name}</Link></TableCell>
              <TableCell><StatusChip status={j.status} /></TableCell>
              <TableCell>{j.architecture_display}</TableCell><TableCell>{j.dataset}</TableCell>
              <TableCell>
                <Box sx={{ display: "flex", alignItems: "center", gap: 1 }}>
                  <LinearProgress variant="determinate" value={j.progress * 100} sx={{ flex: 1, height: 6, borderRadius: 3 }}
                    color={j.status === "failed" ? "error" : j.status === "completed" ? "success" : "primary"} />
                  <span>{j.current_epoch}/{j.total_epochs}</span>
                </Box>
              </TableCell>
              <TableCell align="right">{fmt.pct(j.best_metrics?.val_accuracy)}</TableCell>
              <TableCell align="right">{fmt.duration(j.duration_s || null)}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </Box>
  );
}

export default function Monitor() {
  const { data, error, loading } = useApi<Job[]>("/api/training/jobs", 2000);
  const { current: sys, history } = useSystem();
  const gpu = sys?.gpu.gpus[0];
  const active = data?.filter((j) => ACTIVE.includes(j.status)) ?? [];
  const done = data?.filter((j) => !ACTIVE.includes(j.status)).slice(0, 15) ?? [];
  const t0 = history[0]?.t ?? 0;
  return (
    <Page title="Training monitor" subtitle="Jobs run one at a time in background workers; open a job for live curves and logs"
      actions={<Button variant="contained" component={RouterLink} to="/train">New experiment</Button>}>
      <Loading error={error} loading={loading && !data}>
        <Box sx={{ display: "grid", gap: 2 }}>
          <Panel title={`Active jobs (${active.length})`}>
            {active.length ? <JobTable jobs={active} /> : <Empty>Nothing is training right now.</Empty>}
          </Panel>
          <Cols min={360}>
            <Panel title="GPU">
              <Box sx={{ display: "grid", gap: 1.5 }}>
                <Meter label={gpu?.name ?? "GPU utilization"} percent={gpu ? gpu.utilization : null} detail={gpu?.temperature_c != null ? `${gpu.temperature_c} °C` : undefined} />
                <Meter label="GPU memory" percent={gpu ? (gpu.memory_used_mb / gpu.memory_total_mb) * 100 : null} detail={gpu ? `${fmt.int(gpu.memory_used_mb)} / ${fmt.int(gpu.memory_total_mb)} MB` : undefined} />
                <Meter label="CPU" percent={sys?.cpu_percent ?? null} />
                <Meter label="RAM" percent={sys?.ram_percent ?? null} />
              </Box>
            </Panel>
            <Panel title="Utilization (live)">
              <MetricChart height={200} xKey="s" xLabel="seconds" yDomain={[0, 100]}
                data={history.map((h) => ({ s: Math.round((h.t - t0) / 1000), gpu: h.gpu, gpuMem: +h.gpuMem.toFixed(1) }))}
                series={[{ key: "gpu", label: "GPU %" }, { key: "gpuMem", label: "GPU memory %" }]} />
            </Panel>
          </Cols>
          <Panel title="Recently finished" actions={<Button component={RouterLink} to="/experiments">History</Button>}>
            {done.length ? <JobTable jobs={done} /> : <Empty>No finished jobs yet.</Empty>}
          </Panel>
        </Box>
      </Loading>
    </Page>
  );
}
