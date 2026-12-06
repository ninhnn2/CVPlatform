import type { ReactNode } from "react";
import { Alert, Box, Chip, CircularProgress, LinearProgress, Paper, Typography } from "@mui/material";
import type { JobStatus } from "../types";

export function Page({ title, subtitle, actions, children }: { title: string; subtitle?: ReactNode; actions?: ReactNode; children: ReactNode }) {
  return (
    <Box>
      <Box sx={{ display: "flex", alignItems: "flex-start", gap: 2, mb: 2, flexWrap: "wrap" }}>
        <Box sx={{ flex: 1, minWidth: 200 }}>
          <Typography variant="h5">{title}</Typography>
          {subtitle && <Typography variant="body2" color="text.secondary">{subtitle}</Typography>}
        </Box>
        <Box sx={{ display: "flex", gap: 1, flexWrap: "wrap" }}>{actions}</Box>
      </Box>
      {children}
    </Box>
  );
}

export function Panel({ title, actions, children, sx }: { title?: ReactNode; actions?: ReactNode; children: ReactNode; sx?: object }) {
  return (
    <Paper variant="outlined" sx={{ p: 2, minWidth: 0, ...sx }}>
      {(title || actions) && (
        <Box sx={{ display: "flex", alignItems: "center", mb: 1.5, gap: 1 }}>
          <Typography variant="h6" sx={{ flex: 1 }}>{title}</Typography>
          {actions}
        </Box>
      )}
      {children}
    </Paper>
  );
}

/** Responsive grid: as many columns of at least `min` px as fit. */
export function Cols({ min = 260, children, gap = 2 }: { min?: number; children: ReactNode; gap?: number }) {
  return <Box sx={{ display: "grid", gap, gridTemplateColumns: `repeat(auto-fit, minmax(min(${min}px, 100%), 1fr))` }}>{children}</Box>;
}

export function Stat({ label, value, hint, color }: { label: string; value: ReactNode; hint?: ReactNode; color?: string }) {
  return (
    <Paper variant="outlined" sx={{ p: 2 }}>
      <Typography variant="caption" color="text.secondary" sx={{ textTransform: "uppercase", letterSpacing: 0.6 }}>{label}</Typography>
      <Typography sx={{ fontSize: 26, fontWeight: 600, fontVariantNumeric: "tabular-nums", color: color ?? "text.primary", lineHeight: 1.3 }}>{value}</Typography>
      {hint && <Typography variant="caption" color="text.secondary">{hint}</Typography>}
    </Paper>
  );
}

export function Meter({ label, percent, detail }: { label: string; percent: number | null; detail?: string }) {
  const p = percent ?? 0;
  return (
    <Box>
      <Box sx={{ display: "flex", justifyContent: "space-between", mb: 0.5 }}>
        <Typography variant="body2">{label}</Typography>
        <Typography variant="body2" color="text.secondary" sx={{ fontVariantNumeric: "tabular-nums" }}>
          {percent == null ? "n/a" : `${p.toFixed(0)}%`}{detail ? ` · ${detail}` : ""}
        </Typography>
      </Box>
      <LinearProgress variant="determinate" value={Math.min(100, p)} color={p > 90 ? "error" : p > 75 ? "warning" : "primary"}
        sx={{ height: 8, borderRadius: 4 }} />
    </Box>
  );
}

const STATUS_COLOR: Record<string, "default" | "info" | "success" | "error" | "warning"> = {
  queued: "default", running: "info", stopping: "warning", stopped: "warning", completed: "success", failed: "error",
  processing: "info", ready: "success", invalid: "error",
};

export function StatusChip({ status }: { status: JobStatus | string }) {
  return <Chip size="small" label={status} color={STATUS_COLOR[status] ?? "default"} variant={status === "running" ? "filled" : "outlined"} />;
}

export function Loading({ error, loading, children }: { error?: string | null; loading?: boolean; children?: ReactNode }) {
  if (error) return <Alert severity="error">{error}</Alert>;
  if (loading) return <Box sx={{ p: 4, textAlign: "center" }}><CircularProgress size={28} /></Box>;
  return <>{children}</>;
}

export function Empty({ children }: { children: ReactNode }) {
  return <Typography color="text.secondary" sx={{ py: 3, textAlign: "center" }}>{children}</Typography>;
}

export const mono = { fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace", fontSize: 12 };
export const SERIES = ["#4fd1c5", "#f6ad55", "#63b3ed", "#f687b3", "#b794f4", "#68d391", "#fc8181", "#ecc94b"];
/** Props for a select whose "no filter" option has the empty value. */
export const ANY = { slotProps: { inputLabel: { shrink: true }, select: { displayEmpty: true } } } as const;
