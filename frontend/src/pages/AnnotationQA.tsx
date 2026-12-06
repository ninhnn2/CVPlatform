import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link as RouterLink, useNavigate, useParams, useSearchParams } from "react-router-dom";
import {
  Alert, Box, Button, Chip, Divider, IconButton, MenuItem, Paper, Select, TextField, ToggleButton, ToggleButtonGroup, Tooltip, Typography,
} from "@mui/material";
import DeleteIcon from "@mui/icons-material/DeleteOutlined";
import CheckIcon from "@mui/icons-material/Check";
import BlockIcon from "@mui/icons-material/Block";
import UndoIcon from "@mui/icons-material/Undo";
import RedoIcon from "@mui/icons-material/Redo";
import { ANY, Empty, Loading, Page, Panel, mono } from "../components/common";
import { useApi } from "../hooks";
import { api, fmt } from "../services/api";
import type { LabelProject } from "./Labeling";

export const BOX_COLORS = ["#ff5252", "#40c4ff", "#69f0ae", "#ffd740", "#e040fb", "#ff6e40", "#18ffff", "#b2ff59", "#ff80ab", "#b388ff"];

interface QueueItem { id: string; path: string; width: number; height: number; status: string; flags: string[]; priority: number; num_boxes: number }
interface Ann {
  key: string; id?: string; class_index: number; box: [number, number, number, number]; status: string;
  confidence?: number | null; source?: string; model_name?: string | null; model_version?: string | null; agreed_by?: string[];
}
interface ImageDetail extends QueueItem {
  classes: string[]; annotations: (Omit<Ann, "key"> & { id: string })[]; models: string[]; revision: string;
  history: { action: string; actor: string; before: any; after: any; at: string }[];
}
type Drag =
  | { kind: "draw"; x0: number; y0: number; x1: number; y1: number }
  | { kind: "move"; key: string; dx: number; dy: number; start: [number, number, number, number]; x0: number; y0: number }
  | { kind: "resize"; key: string; handle: string; start: [number, number, number, number] }
  | { kind: "pan"; sx: number; sy: number; tx: number; ty: number };

const HANDLES = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
const STATUS_COLOR: Record<string, "default" | "success" | "error" | "warning" | "info"> = {
  APPROVED: "success", REJECTED: "error", AUTO_GENERATED: "warning", HUMAN_REVIEWED: "info", IMPORTED: "default",
};
const clamp = (v: number) => Math.min(1, Math.max(0, v));

function Chooser() {
  const projects = useApi<LabelProject[]>("/api/labeling/projects");
  return (
    <Page title="Annotation QA" subtitle="Check, correct and approve labels. Choose a label project to open its review queue.">
      <Loading error={projects.error} loading={projects.loading}>
        <Panel>
          {projects.data?.length ? projects.data.map((p) => (
            <Box key={p.id} sx={{ display: "flex", gap: 2, alignItems: "center", py: 0.75 }}>
              <Button variant="outlined" component={RouterLink} to={`/qa/${p.id}`} sx={{ minWidth: 220, justifyContent: "flex-start" }}>{p.name}</Button>
              <Typography variant="body2" color="text.secondary">{fmt.int(p.images.unreviewed)} of {fmt.int(p.images.total)} images to review · dataset {p.dataset}</Typography>
            </Box>
          )) : <Empty>No label project yet. Create one on the Auto Labeling page.</Empty>}
        </Panel>
      </Loading>
    </Page>
  );
}

export default function AnnotationQA() {
  const { projectId } = useParams();
  return projectId ? <Review projectId={projectId} key={projectId} /> : <Chooser />;
}

function Review({ projectId }: { projectId: string }) {
  const navigate = useNavigate();
  const [params, setParams] = useSearchParams();
  const project = useApi<LabelProject>(`/api/labeling/projects/${projectId}`);
  const status = params.get("status") ?? "unreviewed";
  const flag = params.get("flag") ?? "";
  const cls = params.get("class") ?? "";
  const sort = params.get("sort") ?? "priority";
  const setFilter = (k: string, v: string) => { const n = new URLSearchParams(params); if (v) n.set(k, v); else n.delete(k); n.delete("image"); setParams(n, { replace: true }); };
  const query = `/api/labeling/projects/${projectId}/images?limit=500&sort=${sort}` + (status !== "all" ? `&status=${status}` : "") +
    (flag ? `&flag=${flag}` : "") + (cls ? `&class_index=${cls}` : "");
  const queue = useApi<{ total: number; items: QueueItem[] }>(query);
  const items = queue.data?.items ?? [];
  const [currentId, setCurrentId] = useState<string | null>(params.get("image"));
  useEffect(() => {
    if (items.length && (!currentId || !items.some((i) => i.id === currentId))) setCurrentId(items[0].id);
    if (!items.length && queue.data) setCurrentId(null);
  }, [queue.data]);  // eslint-disable-line

  // ---- editor state ----
  const [detail, setDetail] = useState<ImageDetail | null>(null);
  const [anns, setAnns] = useState<Ann[]>([]);
  const [past, setPast] = useState<Ann[][]>([]);
  const [future, setFuture] = useState<Ann[][]>([]);
  const [dirty, setDirty] = useState(false);
  const [selected, setSelected] = useState<string | null>(null);
  const [tool, setTool] = useState<"select" | "draw">("select");
  const [drawClass, setDrawClass] = useState(0);
  const [view, setView] = useState({ k: 1, tx: 0, ty: 0 });
  const [drag, setDrag] = useState<Drag | null>(null);
  const [showRejected, setShowRejected] = useState(false);
  const [hideBoxes, setHideBoxes] = useState(false);
  const [message, setMessage] = useState<{ text: string; error?: boolean } | null>(null);
  const [done, setDone] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const svgRef = useRef<SVGSVGElement>(null);
  const [unit, setUnit] = useState(1);   // image pixels per screen pixel at zoom 1
  const keyCounter = useRef(0);
  const classes = detail?.classes ?? project.data?.classes ?? [];
  const W = detail?.width ?? 1, H = detail?.height ?? 1;

  const load = useCallback(async (id: string) => {
    try {
      const d = await api<ImageDetail>(`/api/labeling/images/${id}`);
      setDetail(d);
      setAnns(d.annotations.map((a) => ({ ...a, key: a.id })));
      setPast([]); setFuture([]); setDirty(false); setSelected(null); setView({ k: 1, tx: 0, ty: 0 });
    } catch (e: any) { setMessage({ text: e.message, error: true }); }
  }, []);
  useEffect(() => { if (currentId) load(currentId); else setDetail(null); }, [currentId, load]);
  useEffect(() => {
    const el = svgRef.current;
    if (!el) return;
    const measure = () => { const r = el.getBoundingClientRect(); if (r.width && r.height) setUnit(Math.max(W / r.width, H / r.height)); };
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [W, H, detail?.id]);

  const commit = (next: Ann[]) => { setPast((p) => [...p.slice(-99), anns]); setFuture([]); setAnns(next); setDirty(true); };
  const undo = () => { if (!past.length) return; setFuture((f) => [anns, ...f]); setAnns(past[past.length - 1]); setPast((p) => p.slice(0, -1)); setDirty(true); };
  const redo = () => { if (!future.length) return; setPast((p) => [...p, anns]); setAnns(future[0]); setFuture((f) => f.slice(1)); setDirty(true); };
  const patch = (key: string, change: Partial<Ann>) => commit(anns.map((a) => (a.key === key ? { ...a, ...change } : a)));
  const remove = (key: string) => { commit(anns.filter((a) => a.key !== key)); setSelected(null); };

  const save = async (imageStatus?: "approved" | "rejected" | "unreviewed"): Promise<boolean> => {
    if (!detail) return false;
    if (!dirty && !imageStatus) return true;
    setBusy(true);
    try {
      const d = await api<ImageDetail & { changes: Record<string, number> }>(`/api/labeling/images/${detail.id}/annotations`, {
        method: "PUT", json: { annotations: anns.map((a) => ({ id: a.id ?? null, class_index: a.class_index, box: a.box, status: a.status })), image_status: imageStatus ?? null, revision: detail.revision } });
      setDetail(d); setAnns(d.annotations.map((a) => ({ ...a, key: a.id }))); setPast([]); setFuture([]); setDirty(false);
      setDone((x) => ({ ...x, [d.id]: d.status }));
      const parts = Object.entries(d.changes).map(([k, v]) => `${v} ${k}`);
      setMessage({ text: imageStatus ? `Image ${imageStatus}${parts.length ? ` · ${parts.join(", ")}` : ""}` : parts.length ? `Saved: ${parts.join(", ")}` : "Saved" });
      return true;
    } catch (e: any) { setMessage({ text: e.message, error: true }); return false; } finally { setBusy(false); }
  };
  const go = async (delta: number) => {
    if (!(await save())) return;
    const i = items.findIndex((x) => x.id === currentId);
    const next = items[i + delta];
    if (next) setCurrentId(next.id);
  };
  const decide = async (s: "approved" | "rejected") => {
    if (!(await save(s))) return;
    const i = items.findIndex((x) => x.id === currentId);
    if (items[i + 1]) setCurrentId(items[i + 1].id);
  };

  // ---- pointer ----
  const toImage = (e: { clientX: number; clientY: number }) => {
    const r = svgRef.current!.getBoundingClientRect();
    const ox = (r.width * unit - W) / 2, oy = (r.height * unit - H) / 2;   // letterbox offsets in image pixels
    const px = (e.clientX - r.left) * unit - ox, py = (e.clientY - r.top) * unit - oy;
    return { x: (px - view.tx) / view.k / W, y: (py - view.ty) / view.k / H, px, py };
  };
  const onDown = (e: React.PointerEvent, target?: { key: string; handle?: string }) => {
    if (!detail) return;
    (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
    const p = toImage(e);
    if (e.button === 1 || e.button === 2 || e.shiftKey) { setDrag({ kind: "pan", sx: p.px, sy: p.py, tx: view.tx, ty: view.ty }); e.preventDefault(); return; }
    if (target && tool === "select") {
      e.stopPropagation();
      const a = anns.find((x) => x.key === target.key)!;
      setSelected(target.key);
      setDrag(target.handle ? { kind: "resize", key: target.key, handle: target.handle, start: a.box }
        : { kind: "move", key: target.key, dx: 0, dy: 0, start: a.box, x0: p.x, y0: p.y });
      return;
    }
    if (tool === "draw") { setSelected(null); setDrag({ kind: "draw", x0: clamp(p.x), y0: clamp(p.y), x1: clamp(p.x), y1: clamp(p.y) }); }
    else { setSelected(null); setDrag({ kind: "pan", sx: p.px, sy: p.py, tx: view.tx, ty: view.ty }); }
  };
  const liveBox = (a: Ann): [number, number, number, number] => {
    if (!drag || (drag.kind !== "move" && drag.kind !== "resize") || drag.key !== a.key) return a.box;
    return drag.kind === "move" ? moved(drag) : resized(drag);
  };
  const moved = (d: Extract<Drag, { kind: "move" }>): [number, number, number, number] => {
    const [x1, y1, x2, y2] = d.start;
    const dx = Math.min(1 - x2, Math.max(-x1, d.dx)), dy = Math.min(1 - y2, Math.max(-y1, d.dy));
    return [x1 + dx, y1 + dy, x2 + dx, y2 + dy];
  };
  const [resizePoint, setResizePoint] = useState<{ x: number; y: number } | null>(null);
  const resized = (d: Extract<Drag, { kind: "resize" }>): [number, number, number, number] => {
    let [x1, y1, x2, y2] = d.start;
    const p = resizePoint;
    if (!p) return d.start;
    if (d.handle.includes("w")) x1 = clamp(p.x);
    if (d.handle.includes("e")) x2 = clamp(p.x);
    if (d.handle.includes("n")) y1 = clamp(p.y);
    if (d.handle.includes("s")) y2 = clamp(p.y);
    return [Math.min(x1, x2), Math.min(y1, y2), Math.max(x1, x2), Math.max(y1, y2)];
  };
  const onMove = (e: React.PointerEvent) => {
    if (!drag) return;
    const p = toImage(e);
    if (drag.kind === "pan") setView((v) => ({ ...v, tx: drag.tx + (p.px - drag.sx), ty: drag.ty + (p.py - drag.sy) }));
    else if (drag.kind === "draw") setDrag({ ...drag, x1: clamp(p.x), y1: clamp(p.y) });
    else if (drag.kind === "move") setDrag({ ...drag, dx: p.x - drag.x0, dy: p.y - drag.y0 });
    else setResizePoint({ x: p.x, y: p.y });
  };
  const onUp = () => {
    if (!drag) return;
    if (drag.kind === "draw") {
      const box: [number, number, number, number] = [Math.min(drag.x0, drag.x1), Math.min(drag.y0, drag.y1), Math.max(drag.x0, drag.x1), Math.max(drag.y0, drag.y1)];
      if ((box[2] - box[0]) * W > 4 && (box[3] - box[1]) * H > 4 && classes.length) {
        const key = `new-${++keyCounter.current}`;
        commit([...anns, { key, class_index: Math.min(drawClass, classes.length - 1), box, status: "HUMAN_REVIEWED", source: "human" }]);
        setSelected(key);
      }
    } else if (drag.kind === "move" || drag.kind === "resize") {
      const a = anns.find((x) => x.key === drag.key);
      if (a) {
        const box = drag.kind === "move" ? moved(drag) : resized(drag);
        if (box.some((v, i) => Math.abs(v - a.box[i]) > 1e-5) && box[2] - box[0] > 1e-3 && box[3] - box[1] > 1e-3)
          patch(a.key, { box, status: a.status === "REJECTED" ? a.status : "HUMAN_REVIEWED" });
      }
    }
    setDrag(null); setResizePoint(null);
  };
  const onWheel = (e: React.WheelEvent) => {
    const p = toImage(e);
    setView((v) => {
      const k = Math.min(40, Math.max(0.2, v.k * (e.deltaY < 0 ? 1.2 : 1 / 1.2)));
      const ix = (p.px - v.tx) / v.k, iy = (p.py - v.ty) / v.k;   // keep the point under the cursor fixed
      return { k, tx: p.px - ix * k, ty: p.py - iy * k };
    });
  };

  // ---- keyboard ----
  const keyState = useRef({ go, decide, undo, redo, remove, patch, selected, anns, classes, save });
  keyState.current = { go, decide, undo, redo, remove, patch, selected, anns, classes, save };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (t.tagName === "INPUT" || t.tagName === "TEXTAREA" || t.isContentEditable) return;
      const s = keyState.current;
      const mod = e.ctrlKey || e.metaKey;
      if (mod && e.key.toLowerCase() === "z") { e.preventDefault(); e.shiftKey ? s.redo() : s.undo(); return; }
      if (mod && e.key.toLowerCase() === "y") { e.preventDefault(); s.redo(); return; }
      if (mod && e.key.toLowerCase() === "s") { e.preventDefault(); s.save(); return; }
      if (mod) return;
      const sel = s.anns.find((a) => a.key === s.selected);
      if (e.key === "Delete" || e.key === "Backspace") { if (sel) { e.preventDefault(); s.remove(sel.key); } }
      else if (e.key === "d" || e.key === "ArrowRight") s.go(1);
      else if (e.key === "a" || e.key === "ArrowLeft") s.go(-1);
      else if (e.key === "Enter") { e.preventDefault(); s.decide("approved"); }
      else if (e.key === "x") s.decide("rejected");
      else if (e.key === "n") setTool("draw");
      else if (e.key === "v" || e.key === "Escape") { setTool("select"); if (e.key === "Escape") setSelected(null); }
      else if (e.key === "f") setView({ k: 1, tx: 0, ty: 0 });
      else if (e.key === "h") setHideBoxes((v) => !v);
      else if (e.key === "r" && sel) s.patch(sel.key, { status: sel.status === "REJECTED" ? "HUMAN_REVIEWED" : "REJECTED" });
      else if (e.key === "t" && sel) s.patch(sel.key, { status: "APPROVED" });
      else if (/^[1-9]$/.test(e.key)) {
        const i = Number(e.key) - 1;
        if (i < s.classes.length) { if (sel) s.patch(sel.key, { class_index: i, status: sel.status === "REJECTED" ? sel.status : "HUMAN_REVIEWED" }); setDrawClass(i); }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const visible = useMemo(() => anns.filter((a) => showRejected || a.status !== "REJECTED"), [anns, showRejected]);
  const px = unit / view.k;   // image pixels per screen pixel at the current zoom
  const index = items.findIndex((x) => x.id === currentId);
  const sel = anns.find((a) => a.key === selected);
  const p = project.data;

  return (
    <Page title={`Annotation QA${p ? ` · ${p.name}` : ""}`}
      subtitle={p ? `${fmt.int(p.images.unreviewed)} to review · ${fmt.int(p.images.approved)} approved · ${fmt.int(p.images.rejected)} rejected` : undefined}
      actions={<><Button onClick={() => navigate("/qa")}>Projects</Button><Button component={RouterLink} to={`/labeling/${projectId}`}>Model runs and export</Button></>}>
      <Loading error={project.error ?? queue.error} loading={project.loading}>
        <Box sx={{ display: "grid", gap: 1.5, gridTemplateColumns: { xs: "1fr", lg: "250px minmax(0, 1fr) 300px" }, alignItems: "start" }}>
          {/* queue */}
          <Paper variant="outlined" sx={{ p: 1.5 }}>
            <Box sx={{ display: "grid", gap: 1.25 }}>
              <TextField select label="Images" value={status} onChange={(e) => setFilter("status", e.target.value)}>
                <MenuItem value="unreviewed">to review</MenuItem><MenuItem value="approved">approved</MenuItem>
                <MenuItem value="rejected">rejected</MenuItem><MenuItem value="all">all</MenuItem>
              </TextField>
              <TextField select label="Suggestion" value={flag} onChange={(e) => setFilter("flag", e.target.value)} {...ANY}>
                <MenuItem value="">any</MenuItem>
                {Object.keys(p?.flag_help ?? {}).map((f) => <MenuItem key={f} value={f}>{f.replace(/_/g, " ")}</MenuItem>)}
              </TextField>
              <TextField select label="Contains class" value={cls} onChange={(e) => setFilter("class", e.target.value)} {...ANY}>
                <MenuItem value="">any</MenuItem>{classes.map((c, i) => <MenuItem key={c} value={String(i)}>{c}</MenuItem>)}
              </TextField>
              <TextField select label="Order" value={sort} onChange={(e) => setFilter("sort", e.target.value)}>
                <MenuItem value="priority">most worth reviewing first</MenuItem><MenuItem value="path">file name</MenuItem>
              </TextField>
            </Box>
            <Typography variant="caption" color="text.secondary" sx={{ display: "block", mt: 1 }}>
              {queue.data ? `${fmt.int(queue.data.total)} images${queue.data.total > items.length ? ` (first ${items.length} shown)` : ""}` : "loading…"}
            </Typography>
            <Box sx={{ mt: 1, maxHeight: "58vh", overflow: "auto" }}>
              {items.map((it) => {
                const st = done[it.id] ?? it.status;
                return (
                  <Box key={it.id} onClick={async () => { if (it.id !== currentId && await save()) setCurrentId(it.id); }}
                    sx={{ display: "flex", gap: 1, p: 0.5, borderRadius: 1, cursor: "pointer", alignItems: "center",
                      bgcolor: it.id === currentId ? "action.selected" : "transparent", "&:hover": { bgcolor: "action.hover" } }}>
                    <img loading="lazy" src={`/api/labeling/images/${it.id}/thumb?size=96`} alt="" style={{ width: 56, height: 42, objectFit: "cover", borderRadius: 4, opacity: st === "unreviewed" ? 1 : 0.55 }} />
                    <Box sx={{ minWidth: 0, flex: 1 }}>
                      <Typography variant="caption" noWrap sx={{ display: "block" }} title={it.path}>{it.path.split("/").pop()}</Typography>
                      <Typography variant="caption" color={st === "approved" ? "success.main" : st === "rejected" ? "error.main" : "text.secondary"} noWrap sx={{ display: "block" }}>
                        {st !== "unreviewed" ? st : `${it.num_boxes} box${it.num_boxes === 1 ? "" : "es"}${it.flags.length ? ` · ${it.flags.length} flag${it.flags.length > 1 ? "s" : ""}` : ""}`}
                      </Typography>
                    </Box>
                  </Box>
                );
              })}
              {queue.data && !items.length && <Empty>Nothing in this queue.</Empty>}
            </Box>
          </Paper>

          {/* editor */}
          <Box sx={{ minWidth: 0 }}>
            <Paper variant="outlined" sx={{ p: 1, mb: 1, display: "flex", gap: 1, alignItems: "center", flexWrap: "wrap" }}>
              <ToggleButtonGroup size="small" exclusive value={tool} onChange={(_, v) => v && setTool(v)}>
                <ToggleButton value="select">Select (V)</ToggleButton><ToggleButton value="draw">Draw box (N)</ToggleButton>
              </ToggleButtonGroup>
              <Select size="small" value={classes.length ? Math.min(drawClass, classes.length - 1) : ""} onChange={(e) => setDrawClass(Number(e.target.value))} sx={{ minWidth: 130 }} displayEmpty>
                {classes.map((c, i) => <MenuItem key={c} value={i}><Box component="span" sx={{ width: 10, height: 10, borderRadius: "50%", bgcolor: BOX_COLORS[i % BOX_COLORS.length], display: "inline-block", mr: 1 }} />{i < 9 ? `${i + 1} · ` : ""}{c}</MenuItem>)}
              </Select>
              <Tooltip title="Undo (Ctrl+Z)"><span><IconButton size="small" onClick={undo} disabled={!past.length}><UndoIcon fontSize="small" /></IconButton></span></Tooltip>
              <Tooltip title="Redo (Ctrl+Shift+Z)"><span><IconButton size="small" onClick={redo} disabled={!future.length}><RedoIcon fontSize="small" /></IconButton></span></Tooltip>
              <Button onClick={() => setView({ k: 1, tx: 0, ty: 0 })}>Fit (F)</Button>
              <Typography variant="caption" color="text.secondary">{(view.k * 100).toFixed(0)}%</Typography>
              <Box sx={{ flex: 1 }} />
              <Typography variant="caption" color="text.secondary">{index >= 0 ? `${index + 1} / ${items.length}` : ""}</Typography>
              <Button onClick={() => go(-1)} disabled={index <= 0 || busy}>Prev (A)</Button>
              <Button onClick={() => go(1)} disabled={index < 0 || index >= items.length - 1 || busy}>Next (D)</Button>
              <Button variant="outlined" onClick={() => save()} disabled={!dirty || busy}>Save</Button>
              <Button color="error" variant="outlined" startIcon={<BlockIcon />} onClick={() => decide("rejected")} disabled={!detail || busy}>Reject image (X)</Button>
              <Button color="success" variant="contained" startIcon={<CheckIcon />} onClick={() => decide("approved")} disabled={!detail || busy}>Approve (Enter)</Button>
            </Paper>
            {message && <Alert severity={message.error ? "error" : "success"} onClose={() => setMessage(null)} sx={{ mb: 1, py: 0 }}
              action={message.error && currentId ? <Button color="inherit" size="small" onClick={() => { setMessage(null); load(currentId); }}>Reload image</Button> : undefined}>{message.text}</Alert>}
            <Paper variant="outlined" sx={{ height: "68vh", bgcolor: "#0b0e13", overflow: "hidden", position: "relative" }}>
              {detail ? (
                <svg ref={svgRef} width="100%" height="100%" viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="xMidYMid meet" data-testid="editor"
                  style={{ cursor: tool === "draw" ? "crosshair" : drag?.kind === "pan" ? "grabbing" : "default", touchAction: "none", userSelect: "none" }}
                  onPointerDown={(e) => onDown(e)} onPointerMove={onMove} onPointerUp={onUp} onPointerLeave={onUp} onWheel={onWheel} onContextMenu={(e) => e.preventDefault()}>
                  <g transform={`translate(${view.tx} ${view.ty}) scale(${view.k})`}>
                    <image href={`/api/labeling/images/${detail.id}/file`} x={0} y={0} width={W} height={H} preserveAspectRatio="none" />
                    {!hideBoxes && visible.map((a) => {
                      const b = liveBox(a);
                      const color = BOX_COLORS[a.class_index % BOX_COLORS.length];
                      const isSel = a.key === selected;
                      const x = b[0] * W, y = b[1] * H, w = (b[2] - b[0]) * W, h = (b[3] - b[1]) * H;
                      const label = `${classes[a.class_index] ?? a.class_index}${a.confidence != null ? ` ${(a.confidence * 100).toFixed(0)}%` : ""}`;
                      const fs = 12 * px;
                      return (
                        <g key={a.key} opacity={a.status === "REJECTED" ? 0.45 : 1}>
                          <rect x={x} y={y} width={w} height={h} fill={color} fillOpacity={isSel ? 0.18 : 0.05} stroke={color}
                            strokeWidth={(isSel ? 2.5 : 1.5) * px} strokeDasharray={a.status === "REJECTED" ? `${5 * px} ${4 * px}` : a.status === "AUTO_GENERATED" ? `${8 * px} ${3 * px}` : undefined}
                            style={{ cursor: tool === "select" ? "move" : "crosshair" }} onPointerDown={(e) => onDown(e, { key: a.key })} />
                          <rect x={x} y={y - fs * 1.35} width={label.length * fs * 0.62 + 6 * px} height={fs * 1.35} fill={color} pointerEvents="none" />
                          <text x={x + 3 * px} y={y - fs * 0.35} fontSize={fs} fill="#0b0e13" fontFamily="ui-monospace, monospace" pointerEvents="none">{label}</text>
                          {isSel && tool === "select" && HANDLES.map((hd) => {
                            const hx = hd.includes("w") ? x : hd.includes("e") ? x + w : x + w / 2;
                            const hy = hd.includes("n") ? y : hd.includes("s") ? y + h : y + h / 2;
                            const s = 9 * px;
                            return <rect key={hd} x={hx - s / 2} y={hy - s / 2} width={s} height={s} fill="#fff" stroke={color} strokeWidth={1.5 * px}
                              style={{ cursor: `${hd}-resize` }} onPointerDown={(e) => onDown(e, { key: a.key, handle: hd })} />;
                          })}
                        </g>
                      );
                    })}
                    {drag?.kind === "draw" && (
                      <rect x={Math.min(drag.x0, drag.x1) * W} y={Math.min(drag.y0, drag.y1) * H} width={Math.abs(drag.x1 - drag.x0) * W} height={Math.abs(drag.y1 - drag.y0) * H}
                        fill="none" stroke={BOX_COLORS[drawClass % BOX_COLORS.length]} strokeWidth={2 * px} strokeDasharray={`${4 * px} ${3 * px}`} pointerEvents="none" />
                    )}
                  </g>
                </svg>
              ) : <Box sx={{ p: 4 }}><Empty>{queue.loading ? "Loading…" : "No image selected."}</Empty></Box>}
            </Paper>
            <Typography variant="caption" color="text.secondary" sx={{ display: "block", mt: 0.5 }}>
              Wheel: zoom · drag background or Shift+drag: pan · 1–9: class · Delete: remove box · R: reject box · T: approve box · H: hide boxes · Ctrl+S: save.
              Dashed = proposed by a model and not yet decided. Changes are saved when you move to another image.
            </Typography>
          </Box>

          {/* side panel */}
          <Paper variant="outlined" sx={{ p: 1.5, maxHeight: "86vh", overflow: "auto" }}>
            {detail ? (
              <>
                <Typography variant="body2" sx={{ wordBreak: "break-all" }}>{detail.path}</Typography>
                <Typography variant="caption" color="text.secondary">{detail.width}×{detail.height} · {(done[detail.id] ?? detail.status)}{dirty ? " · unsaved changes" : ""}</Typography>
                {detail.flags.length > 0 && (
                  <Box sx={{ mt: 1 }}>
                    {detail.flags.map((f) => <Tooltip key={f} title={p?.flag_help?.[f] ?? ""}><Chip size="small" color="warning" variant="outlined" label={f.replace(/_/g, " ")} sx={{ mr: 0.5, mb: 0.5 }} /></Tooltip>)}
                    <Typography variant="caption" color="text.secondary" sx={{ display: "block" }}>Suggestions of what to check, not errors. Priority {detail.priority.toFixed(2)}.</Typography>
                  </Box>
                )}
                {detail.models.length > 0 && <Typography variant="caption" color="text.secondary" sx={{ display: "block", mt: 0.5 }}>Processed by: {detail.models.join(", ")}</Typography>}
                <Divider sx={{ my: 1 }} />
                <Box sx={{ display: "flex", alignItems: "center" }}>
                  <Typography variant="h6" sx={{ flex: 1 }}>Boxes ({anns.filter((a) => a.status !== "REJECTED").length})</Typography>
                  <Button onClick={() => setShowRejected((v) => !v)}>{showRejected ? "Hide" : "Show"} rejected ({anns.filter((a) => a.status === "REJECTED").length})</Button>
                </Box>
                {visible.map((a) => (
                  <Box key={a.key} onClick={() => setSelected(a.key)} sx={{ p: 0.75, mb: 0.5, borderRadius: 1, border: 1, cursor: "pointer",
                    borderColor: a.key === selected ? BOX_COLORS[a.class_index % BOX_COLORS.length] : "divider", bgcolor: a.key === selected ? "action.selected" : "transparent" }}>
                    <Box sx={{ display: "flex", gap: 0.5, alignItems: "center" }}>
                      <Select size="small" variant="standard" value={a.class_index} onClick={(e) => e.stopPropagation()} sx={{ flex: 1, fontSize: 13 }}
                        onChange={(e) => patch(a.key, { class_index: Number(e.target.value), status: a.status === "REJECTED" ? a.status : "HUMAN_REVIEWED" })}>
                        {classes.map((c, i) => <MenuItem key={c} value={i}>{c}</MenuItem>)}
                      </Select>
                      <Tooltip title="Approve box (T)"><IconButton size="small" color={a.status === "APPROVED" ? "success" : "default"} onClick={(e) => { e.stopPropagation(); patch(a.key, { status: "APPROVED" }); }}><CheckIcon fontSize="small" /></IconButton></Tooltip>
                      <Tooltip title={a.status === "REJECTED" ? "Restore box" : "Reject box (R): kept in the history, left out of exports"}><IconButton size="small" color={a.status === "REJECTED" ? "error" : "default"} onClick={(e) => { e.stopPropagation(); patch(a.key, { status: a.status === "REJECTED" ? "HUMAN_REVIEWED" : "REJECTED" }); }}><BlockIcon fontSize="small" /></IconButton></Tooltip>
                      <Tooltip title="Delete box (Del)"><IconButton size="small" onClick={(e) => { e.stopPropagation(); remove(a.key); }}><DeleteIcon fontSize="small" /></IconButton></Tooltip>
                    </Box>
                    <Box sx={{ display: "flex", gap: 0.5, alignItems: "center", mt: 0.5, flexWrap: "wrap" }}>
                      <Chip size="small" label={a.status.replace(/_/g, " ").toLowerCase()} color={STATUS_COLOR[a.status]} variant="outlined" sx={{ height: 18, fontSize: 10 }} />
                      <Typography variant="caption" color="text.secondary">
                        {a.source === "model" ? `${a.model_name}:${a.model_version}` : a.source ?? "new"}{a.confidence != null ? ` · ${(a.confidence * 100).toFixed(1)}%` : ""}
                      </Typography>
                    </Box>
                    {(a.agreed_by?.length ?? 0) > 0 && <Typography variant="caption" color="success.main" sx={{ display: "block" }}>also found by {a.agreed_by!.join(", ")}</Typography>}
                  </Box>
                ))}
                {!visible.length && <Typography variant="body2" color="text.secondary" sx={{ py: 1 }}>No boxes. Approving marks this image as a background image.</Typography>}
                {sel && <Typography variant="caption" sx={{ ...mono, display: "block", mt: 0.5 }} color="text.secondary">
                  x {(sel.box[0] * W).toFixed(0)} y {(sel.box[1] * H).toFixed(0)} w {((sel.box[2] - sel.box[0]) * W).toFixed(0)} h {((sel.box[3] - sel.box[1]) * H).toFixed(0)} px
                </Typography>}
                <Divider sx={{ my: 1 }} />
                <Typography variant="h6">Review history</Typography>
                {detail.history.length ? detail.history.slice(0, 30).map((h, i) => (
                  <Typography key={i} variant="caption" sx={{ display: "block" }} color="text.secondary">
                    {new Date(h.at).toLocaleString()} · {h.actor} · <b>{h.action.replace(/_/g, " ")}</b>
                    {h.before?.class_index != null && h.after?.class_index != null && h.before.class_index !== h.after.class_index ? ` ${classes[h.before.class_index]} → ${classes[h.after.class_index]}` : ""}
                  </Typography>
                )) : <Typography variant="caption" color="text.secondary">No human changes yet.</Typography>}
              </>
            ) : <Empty>Select an image.</Empty>}
          </Paper>
        </Box>
      </Loading>
    </Page>
  );
}
