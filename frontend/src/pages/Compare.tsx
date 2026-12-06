import { useState } from "react";
import { Link as RouterLink, useSearchParams } from "react-router-dom";
import { Box, Button, FormControlLabel, Link, Switch, Table, TableBody, TableCell, TableHead, TableRow } from "@mui/material";
import { Cols, Loading, Page, Panel, SERIES, StatusChip, mono } from "../components/common";
import { MetricChart } from "../components/charts";
import { useApi } from "../hooks";
import { fmt } from "../services/api";
import type { EpochRecord, Job } from "../types";

interface Comparison { experiments: Job[]; config_keys: string[]; differing_keys: string[]; flat_configs: Record<string, any>[] }

export default function Compare() {
  const [params] = useSearchParams();
  const { data, error, loading } = useApi<Comparison>(`/api/experiments/compare?ids=${params.get("ids") ?? ""}`);
  const [onlyDiff, setOnlyDiff] = useState(true);
  const exps = data?.experiments ?? [];
  const merged = (key: keyof EpochRecord) => {
    const n = Math.max(0, ...exps.map((e) => e.history?.length ?? 0));
    return Array.from({ length: n }, (_, i) => {
      const row: Record<string, any> = { epoch: i + 1 };
      exps.forEach((e, k) => { const r = e.history?.[i]; if (r) row[`e${k}`] = r[key]; });
      return row;
    });
  };
  const series = exps.map((e, k) => ({ key: `e${k}`, label: e.name, color: SERIES[k % SERIES.length] }));
  const bestOf = (k: string, lower = false) => {
    const vals = exps.map((e) => e.best_metrics?.[k]).filter((v) => v != null) as number[];
    return vals.length ? (lower ? Math.min(...vals) : Math.max(...vals)) : null;
  };
  const metricRows: [string, string, boolean, (v?: number) => string][] = [
    ["Best val accuracy", "val_accuracy", false, (v) => fmt.pct(v, 2)], ["Val F1", "val_f1", false, (v) => fmt.pct(v, 2)],
    ["Val precision", "val_precision", false, (v) => fmt.pct(v, 2)], ["Val recall", "val_recall", false, (v) => fmt.pct(v, 2)],
    ["Val loss", "val_loss", true, (v) => fmt.num(v)], ["Best epoch", "epoch", false, (v) => (v == null ? "–" : String(v))],
  ];
  const keys = (onlyDiff ? data?.differing_keys : data?.config_keys) ?? [];
  return (
    <Page title="Experiment comparison" subtitle={`${exps.length} experiments`} actions={<Button component={RouterLink} to="/experiments">Back to history</Button>}>
      <Loading error={error} loading={loading}>
        {data && (
          <Box sx={{ display: "grid", gap: 2 }}>
            <Panel title="Results">
              <Box sx={{ overflowX: "auto" }}>
                <Table size="small">
                  <TableHead><TableRow><TableCell />{exps.map((e, k) => (
                    <TableCell key={e.id} align="right"><Box component="span" sx={{ display: "inline-block", width: 10, height: 10, borderRadius: "50%", bgcolor: SERIES[k % SERIES.length], mr: 1 }} />
                      <Link component={RouterLink} to={`/jobs/${e.job_id}`}>{e.name}</Link></TableCell>))}</TableRow></TableHead>
                  <TableBody>
                    <TableRow><TableCell>Status</TableCell>{exps.map((e) => <TableCell key={e.id} align="right"><StatusChip status={e.status} /></TableCell>)}</TableRow>
                    <TableRow><TableCell>Model</TableCell>{exps.map((e) => <TableCell key={e.id} align="right">{e.architecture_display}</TableCell>)}</TableRow>
                    <TableRow><TableCell>Dataset</TableCell>{exps.map((e) => <TableCell key={e.id} align="right">{e.dataset}</TableCell>)}</TableRow>
                    {metricRows.map(([label, key, lower, f]) => {
                      const best = key === "epoch" ? null : bestOf(key, lower);
                      return (
                        <TableRow key={key}><TableCell>{label}</TableCell>
                          {exps.map((e) => {
                            const v = e.best_metrics?.[key];
                            return <TableCell key={e.id} align="right" sx={{ fontVariantNumeric: "tabular-nums", fontWeight: v != null && v === best ? 700 : 400, color: v != null && v === best ? "primary.main" : undefined }}>{f(v)}</TableCell>;
                          })}
                        </TableRow>
                      );
                    })}
                    <TableRow><TableCell>Epochs run</TableCell>{exps.map((e) => <TableCell key={e.id} align="right">{e.current_epoch}/{e.total_epochs}</TableCell>)}</TableRow>
                    <TableRow><TableCell>Training time</TableCell>{exps.map((e) => <TableCell key={e.id} align="right">{fmt.duration(e.duration_s || null)}</TableCell>)}</TableRow>
                  </TableBody>
                </Table>
              </Box>
            </Panel>
            <Cols min={420}>
              <Panel title="Validation accuracy"><MetricChart data={merged("val_accuracy")} series={series} percent xLabel="epoch" /></Panel>
              <Panel title="Validation loss"><MetricChart data={merged("val_loss")} series={series} xLabel="epoch" /></Panel>
              <Panel title="Training loss"><MetricChart data={merged("train_loss")} series={series} xLabel="epoch" /></Panel>
              <Panel title="Learning rate"><MetricChart data={merged("lr")} series={series} xLabel="epoch" /></Panel>
            </Cols>
            <Panel title="Configuration" actions={<FormControlLabel control={<Switch size="small" checked={onlyDiff} onChange={(e) => setOnlyDiff(e.target.checked)} />} label="only differences" />}>
              <Box sx={{ overflowX: "auto" }}>
                <Table size="small">
                  <TableHead><TableRow><TableCell>Parameter</TableCell>{exps.map((e) => <TableCell key={e.id}>{e.name}</TableCell>)}</TableRow></TableHead>
                  <TableBody>
                    {keys.map((k) => (
                      <TableRow key={k}>
                        <TableCell sx={mono}>{k}</TableCell>
                        {data.flat_configs.map((c, i) => <TableCell key={i} sx={{ ...mono, color: data.differing_keys.includes(k) ? "secondary.main" : undefined }}>{JSON.stringify(c[k] ?? null)}</TableCell>)}
                      </TableRow>
                    ))}
                    {keys.length === 0 && <TableRow><TableCell colSpan={exps.length + 1}>The configurations are identical.</TableCell></TableRow>}
                  </TableBody>
                </Table>
              </Box>
            </Panel>
          </Box>
        )}
      </Loading>
    </Page>
  );
}
