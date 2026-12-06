import { Box, Tooltip as MuiTooltip, Typography, useTheme } from "@mui/material";
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { SERIES } from "./common";

export interface Series { key: string; label: string; color?: string; dashed?: boolean }

/** Line chart over rows of {[xKey]: number, [series.key]: number}. */
export function MetricChart({ data, series, xKey = "epoch", xLabel, height = 240, yDomain, log, percent }: {
  data: Record<string, any>[]; series: Series[]; xKey?: string; xLabel?: string; height?: number;
  yDomain?: [number | "auto", number | "auto"]; log?: boolean; percent?: boolean;
}) {
  const theme = useTheme();
  const axis = { fontSize: 11, fill: theme.palette.text.secondary };
  const tick = (v: number) => (percent ? `${(v * 100).toFixed(0)}%` : Math.abs(v) < 0.01 && v !== 0 ? v.toExponential(0) : String(+v.toFixed(3)));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data} margin={{ top: 4, right: 12, bottom: xLabel ? 16 : 0, left: 0 }}>
        <CartesianGrid stroke={theme.palette.divider} strokeDasharray="3 3" />
        <XAxis dataKey={xKey} type="number" domain={["dataMin", "dataMax"]} tick={axis} allowDecimals={xKey !== "epoch"}
          label={xLabel ? { value: xLabel, position: "insideBottom", offset: -8, ...axis } : undefined} />
        <YAxis tick={axis} width={52} domain={yDomain ?? ["auto", "auto"]} scale={log ? "log" : "auto"} tickFormatter={tick} />
        <Tooltip contentStyle={{ background: theme.palette.background.paper, border: `1px solid ${theme.palette.divider}`, fontSize: 12 }}
          formatter={(v: any) => (typeof v === "number" ? (percent ? `${(v * 100).toFixed(2)}%` : v.toPrecision(4)) : v)}
          labelFormatter={(l: any) => `${xLabel ?? xKey} ${typeof l === "number" ? +l.toFixed(4) : l}`} />
        <Legend verticalAlign="top" height={series.length > 4 ? 56 : 28} wrapperStyle={{ fontSize: 12 }} />
        {series.map((s, i) => (
          <Line key={s.key} type="monotone" dataKey={s.key} name={s.label} stroke={s.color ?? SERIES[i % SERIES.length]}
            strokeWidth={2} dot={data.length < 40 ? { r: 2 } : false} strokeDasharray={s.dashed ? "5 4" : undefined}
            isAnimationActive={false} connectNulls />
        ))}
      </LineChart>
    </ResponsiveContainer>
  );
}

export function ConfusionMatrix({ matrix, classes }: { matrix: number[][]; classes: string[] }) {
  const theme = useTheme();
  const n = classes.length;
  const cell = n <= 6 ? 64 : n <= 12 ? 44 : n <= 25 ? 26 : 14;
  const showNumbers = cell >= 26;
  return (
    <Box sx={{ overflow: "auto" }}>
      <Typography variant="caption" color="text.secondary">rows: true class · columns: predicted · colour: share of the row</Typography>
      <Box sx={{ display: "grid", gridTemplateColumns: `minmax(60px, max-content) repeat(${n}, ${cell}px)`, gap: "2px", mt: 1, alignItems: "center" }}>
        <Box />
        {classes.map((c) => (
          <Typography key={c} variant="caption" noWrap title={c} sx={{ textAlign: "center", color: "text.secondary", fontSize: cell < 44 ? 9 : 11 }}>{c}</Typography>
        ))}
        {matrix.map((row, i) => {
          const total = row.reduce((a, b) => a + b, 0) || 1;
          return [
            <Typography key={`l${i}`} variant="caption" noWrap title={classes[i]} sx={{ pr: 1, textAlign: "right", color: "text.secondary", maxWidth: 140 }}>{classes[i]}</Typography>,
            ...row.map((v, j) => {
              const share = v / total;
              const base = i === j ? "79, 209, 197" : "252, 129, 129";
              return (
                <MuiTooltip key={`${i}-${j}`} title={`true ${classes[i]} → predicted ${classes[j]}: ${v} (${(share * 100).toFixed(1)}%)`}>
                  <Box sx={{ height: cell, display: "flex", alignItems: "center", justifyContent: "center", borderRadius: 0.5,
                    fontSize: 12, fontVariantNumeric: "tabular-nums",
                    bgcolor: v ? `rgba(${base}, ${0.15 + 0.85 * share})` : theme.palette.action.hover,
                    color: share > 0.55 ? "#0d1117" : "text.primary" }}>
                    {showNumbers ? v : ""}
                  </Box>
                </MuiTooltip>
              );
            }),
          ];
        })}
      </Box>
    </Box>
  );
}
