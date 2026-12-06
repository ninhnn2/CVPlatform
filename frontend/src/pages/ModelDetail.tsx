import { useState } from "react";
import { Link as RouterLink, useParams } from "react-router-dom";
import { Alert, Box, Button, Checkbox, FormControlLabel, Table, TableBody, TableCell, TableHead, TableRow, TextField } from "@mui/material";
import { Cols, Loading, Page, Panel, Stat, mono } from "../components/common";
import { useApi } from "../hooks";
import { fmt } from "../services/api";
import type { Architecture, ModelStats } from "../types";

export default function ModelDetail() {
  const { name } = useParams();
  const arch = useApi<Architecture>(`/api/models/${name}`);
  const [form, setForm] = useState({ num_classes: 10, image_size: 0, freeze: false });
  const [applied, setApplied] = useState(form);
  const size = applied.image_size || arch.data?.default_image_size;
  const stats = useApi<ModelStats>(arch.data ? `/api/models/${name}/stats?num_classes=${applied.num_classes}&image_size=${size}&freeze_backbone=${applied.freeze}` : null);
  const a = arch.data;
  return (
    <Page title={a?.display_name ?? "Model"} subtitle={a?.description}
      actions={<><Button component={RouterLink} to="/models">Back</Button>{a && <Button variant="contained" component={RouterLink} to={`/train?model=${a.name}`}>Train this model</Button>}</>}>
      <Loading error={arch.error} loading={arch.loading}>
        {a && (
          <Box sx={{ display: "grid", gap: 2 }}>
            <Panel title="Configuration">
              <Box sx={{ display: "flex", gap: 1.5, flexWrap: "wrap", alignItems: "center" }}>
                <TextField label="Number of classes" type="number" value={form.num_classes} sx={{ width: 150 }}
                  onChange={(e) => setForm({ ...form, num_classes: Number(e.target.value) })} />
                <TextField label="Input resolution" type="number" value={form.image_size || a.default_image_size} sx={{ width: 150 }}
                  onChange={(e) => setForm({ ...form, image_size: Number(e.target.value) })} helperText={`min ${a.min_image_size}px`} />
                <FormControlLabel control={<Checkbox checked={form.freeze} onChange={(e) => setForm({ ...form, freeze: e.target.checked })} />} label="Freeze backbone" />
                <Button variant="outlined" onClick={() => setApplied(form)}>Compute</Button>
                <Box sx={{ flex: 1 }} />
                <span>Pretrained weights: {a.pretrained_available ? a.pretrained_source : "none"}</span>
              </Box>
            </Panel>
            <Loading error={stats.error} loading={stats.loading}>
              {stats.data && (
                <>
                  <Cols min={170}>
                    <Stat label="Parameters" value={fmt.big(stats.data.total_params)} hint={fmt.int(stats.data.total_params)} />
                    <Stat label="Trainable" value={fmt.big(stats.data.trainable_params)} hint={fmt.pct(stats.data.trainable_params / stats.data.total_params) + " of all"} />
                    <Stat label="FLOPs / image" value={fmt.big(stats.data.flops)} hint={stats.data.flops_error ?? `at ${stats.data.input_shape[2]}×${stats.data.input_shape[3]}`} />
                    <Stat label="Weights (FP32)" value={`${stats.data.size_mb_fp32} MB`} />
                  </Cols>
                  {stats.data.flops_error && <Alert severity="warning">FLOPs could not be estimated: {stats.data.flops_error}</Alert>}
                  <Panel title={`Layer summary (${stats.data.layers.length} leaf layers)`}>
                    <Box sx={{ maxHeight: 480, overflow: "auto" }}>
                      <Table size="small" stickyHeader>
                        <TableHead><TableRow><TableCell>#</TableCell><TableCell>Layer</TableCell><TableCell>Type</TableCell><TableCell>Output shape</TableCell><TableCell align="right">Parameters</TableCell></TableRow></TableHead>
                        <TableBody>
                          {stats.data.layers.map((l, i) => (
                            <TableRow key={i}>
                              <TableCell>{i + 1}</TableCell><TableCell sx={mono}>{l.name}</TableCell><TableCell>{l.type}</TableCell>
                              <TableCell sx={mono}>{l.output_shape ? `[${l.output_shape.join(", ")}]` : "–"}</TableCell>
                              <TableCell align="right" sx={mono}>{fmt.int(l.params)}</TableCell>
                            </TableRow>
                          ))}
                        </TableBody>
                      </Table>
                    </Box>
                  </Panel>
                </>
              )}
            </Loading>
          </Box>
        )}
      </Loading>
    </Page>
  );
}
