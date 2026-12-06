import { Box, Button, Chip, Table, TableBody, TableCell, TableRow, Typography } from "@mui/material";
import { Cols, Loading, Page, Panel, mono } from "../components/common";
import { useApi } from "../hooks";

interface Health { status: string; checks: Record<string, { ok: boolean; detail: string }> }
interface Info { versions: Record<string, string>; settings: Record<string, any>; capabilities: Record<string, string[]> }

function KeyValues({ rows }: { rows: [string, any][] }) {
  return (
    <Table size="small"><TableBody>
      {rows.map(([k, v]) => (
        <TableRow key={k}><TableCell sx={{ color: "text.secondary", width: "40%" }}>{k}</TableCell>
          <TableCell sx={{ ...mono, wordBreak: "break-all" }}>{Array.isArray(v) ? v.join(", ") : String(v ?? "–")}</TableCell></TableRow>
      ))}
    </TableBody></Table>
  );
}

export default function Settings() {
  const health = useApi<Health>("/api/system/health", 5000);
  const info = useApi<Info>("/api/system/info");
  const storage = useApi<Record<string, number>>("/api/system/storage");
  return (
    <Page title="System settings" subtitle="Service health, environment and storage. Settings are read from the server's environment (.env)."
      actions={<>
        <Button href="/docs" target="_blank">API documentation</Button>
        {info.data?.settings.mlflow_ui_url && <Button href={info.data.settings.mlflow_ui_url} target="_blank">Open MLflow</Button>}
      </>}>
      <Loading error={health.error ?? info.error} loading={health.loading || info.loading}>
        <Cols min={400}>
          <Panel title="Services" actions={health.data && <Chip size="small" label={health.data.status} color={health.data.status === "ok" ? "success" : "warning"} />}>
            <Table size="small"><TableBody>
              {health.data && Object.entries(health.data.checks).map(([name, c]) => (
                <TableRow key={name}>
                  <TableCell sx={{ textTransform: "capitalize", width: "25%" }}>{name}</TableCell>
                  <TableCell sx={{ width: 90 }}><Chip size="small" variant="outlined" label={c.ok ? "ok" : name === "gpu" || name === "mlflow" ? "off" : "down"} color={c.ok ? "success" : name === "gpu" || name === "mlflow" ? "default" : "error"} /></TableCell>
                  <TableCell sx={{ ...mono, wordBreak: "break-all" }}>{c.detail}</TableCell>
                </TableRow>
              ))}
            </TableBody></Table>
          </Panel>
          <Panel title="Environment">{info.data && <KeyValues rows={Object.entries(info.data.versions)} />}</Panel>
          <Panel title="Configuration">{info.data && <KeyValues rows={[...Object.entries(info.data.settings), ...Object.entries(info.data.capabilities)]} />}</Panel>
          <Panel title="Platform storage">
            {storage.data && <KeyValues rows={Object.entries(storage.data).map(([k, v]) => [k, `${v} MB`])} />}
            <Typography variant="caption" color="text.secondary">Datasets, run outputs (checkpoints, logs, TensorBoard), registry copies and exported artifacts live on disk; the database stores only their paths.</Typography>
          </Panel>
        </Cols>
        <Box sx={{ mt: 2 }} />
      </Loading>
    </Page>
  );
}
