/** Interactive experiments of the CNN Learning Lab. Everything except the overfitting run is computed in the browser. */
import { useEffect, useMemo, useRef, useState } from "react";
import { Alert, Box, Button, Checkbox, FormControlLabel, LinearProgress, MenuItem, Slider, Table, TableBody, TableCell, TableHead, TableRow, TextField, Typography } from "@mui/material";
import { Cols, Stat, mono } from "./common";
import { MetricChart } from "./charts";
import { api, fmt } from "../services/api";

const S = 160;   // working resolution of the image experiments

function Num({ label, value, onChange, min, max, step = 1, width = 110 }: { label: string; value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number; width?: number }) {
  return <TextField label={label} type="number" value={value} onChange={(e) => onChange(Number(e.target.value))} sx={{ width }} slotProps={{ htmlInput: { min, max, step } }} />;
}
function Slide({ label, value, onChange, min, max, step, format }: { label: string; value: number; onChange: (v: number) => void; min: number; max: number; step: number; format?: (v: number) => string }) {
  return (
    <Box sx={{ minWidth: 180 }}>
      <Typography variant="caption" color="text.secondary">{label}: <b>{format ? format(value) : value}</b></Typography>
      <Slider size="small" value={value} min={min} max={max} step={step} onChange={(_, v) => onChange(v as number)} />
    </Box>
  );
}

/** A synthetic test picture: shapes with horizontal, vertical and diagonal edges, plus texture. */
function demoImage(): Float32Array {
  const a = new Float32Array(S * S);
  for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
    let v = 0.15 + 0.1 * (x / S);
    if (x > 20 && x < 70 && y > 20 && y < 70) v = 0.85;                              // square
    if ((x - 115) ** 2 + (y - 45) ** 2 < 28 ** 2) v = 0.65;                          // disc
    if (y > 95 && y < 145 && x > 20 + (y - 95) * 0.6 && x < 60 + (y - 95) * 0.6) v = 0.5;  // slanted bar
    if (x > 95 && y > 95 && x < 150 && y < 150) v = ((x >> 3) + (y >> 3)) % 2 ? 0.9 : 0.2;  // checkerboard
    a[y * S + x] = v;
  }
  return a;
}
async function fileToGray(file: File): Promise<Float32Array> {
  const bmp = await createImageBitmap(file);
  const c = document.createElement("canvas");
  c.width = c.height = S;
  const ctx = c.getContext("2d")!;
  const k = Math.max(S / bmp.width, S / bmp.height);
  ctx.drawImage(bmp, (S - bmp.width * k) / 2, (S - bmp.height * k) / 2, bmp.width * k, bmp.height * k);
  const d = ctx.getImageData(0, 0, S, S).data;
  const a = new Float32Array(S * S);
  for (let i = 0; i < S * S; i++) a[i] = (0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]) / 255;
  return a;
}
function Gray({ data, w, h, size = 220, signed, title }: { data: Float32Array; w: number; h: number; size?: number; signed?: boolean; title: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c || !w || !h) return;
    c.width = w; c.height = h;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(w, h);
    let lo = Infinity, hi = -Infinity;
    for (const v of data) { if (v < lo) lo = v; if (v > hi) hi = v; }
    const m = Math.max(Math.abs(lo), Math.abs(hi)) || 1;
    for (let i = 0; i < w * h; i++) {
      const v = data[i];
      if (signed) {   // blue = negative, red = positive, black = zero
        const t = Math.min(1, Math.abs(v) / m);
        img.data[4 * i] = v > 0 ? 255 * t : 0; img.data[4 * i + 1] = 40 * t; img.data[4 * i + 2] = v < 0 ? 255 * t : 0;
      } else {
        const g = hi - lo < 1e-9 ? 0 : ((v - lo) / (hi - lo)) * 255;
        img.data[4 * i] = img.data[4 * i + 1] = img.data[4 * i + 2] = g;
      }
      img.data[4 * i + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
  }, [data, w, h, signed]);
  return (
    <Box>
      <Typography variant="caption" color="text.secondary">{title} · {w}×{h}</Typography><br />
      <canvas ref={ref} style={{ width: size, height: size * (h / Math.max(w, 1)), imageRendering: "pixelated", borderRadius: 4, border: "1px solid rgba(128,128,128,0.4)" }} />
    </Box>
  );
}
function useImage() {
  const [img, setImg] = useState<Float32Array>(() => demoImage());
  const picker = (
    <Box sx={{ display: "flex", gap: 1 }}>
      <Button variant="outlined" component="label">Tải ảnh lên<input hidden type="file" accept="image/*" onChange={async (e) => { const f = e.target.files?.[0]; if (f) setImg(await fileToGray(f)); }} /></Button>
      <Button onClick={() => setImg(demoImage())}>Ảnh mẫu</Button>
    </Box>
  );
  return { img, picker };
}

// ---- convolution -------------------------------------------------------------

const KERNELS: Record<string, number[][]> = {
  "Giữ nguyên (identity)": [[0, 0, 0], [0, 1, 0], [0, 0, 0]],
  "Làm mờ (box blur)": [[1, 1, 1], [1, 1, 1], [1, 1, 1]].map((r) => r.map((v) => +(v / 9).toFixed(3))),
  "Gaussian blur": [[1, 2, 1], [2, 4, 2], [1, 2, 1]].map((r) => r.map((v) => v / 16)),
  "Làm nét (sharpen)": [[0, -1, 0], [-1, 5, -1], [0, -1, 0]],
  "Sobel X (cạnh dọc)": [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
  "Sobel Y (cạnh ngang)": [[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
  "Laplacian (mọi cạnh)": [[0, 1, 0], [1, -4, 1], [0, 1, 0]],
  "Emboss": [[-2, -1, 0], [-1, 1, 1], [0, 1, 2]],
};
export function convolve(src: Float32Array, w: number, h: number, k: number[][], stride: number, pad: number) {
  const ks = k.length;
  const ow = Math.floor((w + 2 * pad - ks) / stride) + 1, oh = Math.floor((h + 2 * pad - ks) / stride) + 1;
  if (ow <= 0 || oh <= 0) return { data: new Float32Array(0), w: 0, h: 0 };
  const out = new Float32Array(ow * oh);
  for (let oy = 0; oy < oh; oy++) for (let ox = 0; ox < ow; ox++) {
    let s = 0;
    for (let ky = 0; ky < ks; ky++) for (let kx = 0; kx < ks; kx++) {
      const y = oy * stride + ky - pad, x = ox * stride + kx - pad;
      if (x >= 0 && y >= 0 && x < w && y < h) s += src[y * w + x] * k[ky][kx];   // outside the image = zero padding
    }
    out[oy * ow + ox] = s;
  }
  return { data: out, w: ow, h: oh };
}
export function ConvPlayground({ onRun }: { onRun?: (note: string) => void }) {
  const { img, picker } = useImage();
  const [name, setName] = useState("Sobel X (cạnh dọc)");
  const [kernel, setKernel] = useState<number[][]>(KERNELS["Sobel X (cạnh dọc)"]);
  const [stride, setStride] = useState(1);
  const [pad, setPad] = useState(1);
  const [relu, setRelu] = useState(false);
  const out = useMemo(() => {
    const r = convolve(img, S, S, kernel, Math.max(1, stride), Math.max(0, pad));
    if (relu) for (let i = 0; i < r.data.length; i++) r.data[i] = Math.max(0, r.data[i]);
    return r;
  }, [img, kernel, stride, pad, relu]);
  const ks = kernel.length;
  useEffect(() => { onRun?.(`conv ${name}, stride ${stride}, padding ${pad}${relu ? ", ReLU" : ""} → ${out.w}×${out.h}`); }, [name, stride, pad, relu, out.w]);  // eslint-disable-line
  const resize = (n: number) => { const k = Array.from({ length: n }, (_, y) => Array.from({ length: n }, (_, x) => (y === (n - 1) / 2 && x === (n - 1) / 2 ? 1 : 0))); setKernel(k); setName("tuỳ chỉnh"); };
  return (
    <Box sx={{ display: "grid", gap: 1.5 }}>
      <Box sx={{ display: "flex", gap: 1.5, flexWrap: "wrap", alignItems: "center" }}>
        {picker}
        <TextField select label="Kernel" value={name in KERNELS ? name : "tuỳ chỉnh"} onChange={(e) => { if (KERNELS[e.target.value]) { setName(e.target.value); setKernel(KERNELS[e.target.value]); } }} sx={{ minWidth: 200 }}>
          {Object.keys(KERNELS).map((k) => <MenuItem key={k} value={k}>{k}</MenuItem>)}<MenuItem value="tuỳ chỉnh">tuỳ chỉnh</MenuItem>
        </TextField>
        <TextField select label="Kích thước" value={ks} onChange={(e) => resize(Number(e.target.value))} sx={{ width: 100 }}>
          <MenuItem value={3}>3×3</MenuItem><MenuItem value={5}>5×5</MenuItem>
        </TextField>
        <Num label="Stride" value={stride} onChange={(v) => setStride(Math.min(8, Math.max(1, Math.round(v) || 1)))} min={1} max={8} width={90} />
        <Num label="Padding" value={pad} onChange={(v) => setPad(Math.min(8, Math.max(0, Math.round(v) || 0)))} min={0} max={8} width={90} />
        <FormControlLabel control={<Checkbox checked={relu} onChange={(e) => setRelu(e.target.checked)} />} label="ReLU sau tích chập" />
      </Box>
      <Box sx={{ display: "flex", gap: 3, flexWrap: "wrap", alignItems: "flex-start" }}>
        <Box>
          <Typography variant="caption" color="text.secondary">Kernel (sửa trực tiếp)</Typography>
          <Box sx={{ display: "grid", gridTemplateColumns: `repeat(${ks}, 58px)`, gap: 0.5, mt: 0.5 }}>
            {kernel.map((row, y) => row.map((v, x) => (
              <input key={`${y}-${x}`} type="number" step="0.5" value={v} aria-label={`kernel ${y},${x}`}
                onChange={(e) => { const k = kernel.map((r) => [...r]); k[y][x] = Number(e.target.value); setKernel(k); setName("tuỳ chỉnh"); }}
                style={{ width: 58, padding: 4, textAlign: "center", background: v > 0 ? "rgba(252,129,129,0.25)" : v < 0 ? "rgba(99,179,237,0.25)" : "transparent", color: "inherit", border: "1px solid rgba(128,128,128,0.5)", borderRadius: 4, ...mono }} />
            )))}
          </Box>
          <Typography variant="caption" color="text.secondary" sx={{ display: "block", mt: 0.5 }}>tổng = {kernel.flat().reduce((a, b) => a + b, 0).toFixed(2)}</Typography>
        </Box>
        <Gray data={img} w={S} h={S} title="Ảnh vào" />
        <Gray data={out.data} w={out.w} h={out.h} signed={!relu && kernel.flat().some((v) => v < 0)} title="Feature map ra" />
      </Box>
      <Alert severity="info" sx={{ py: 0 }}>
        Kích thước ra = ⌊(W + 2·padding − kernel) / stride⌋ + 1 = ⌊({S} + 2·{pad} − {ks}) / {stride}⌋ + 1 = <b>{out.w}</b>.
        {" "}Đỏ = giá trị dương, xanh = âm, đen = 0. Kernel có tổng bằng 0 chỉ phản ứng với thay đổi (cạnh); tổng bằng 1 giữ nguyên độ sáng.
      </Alert>
    </Box>
  );
}

export function PoolingPlayground() {
  const { img, picker } = useImage();
  const [size, setSize] = useState(2);
  const [stride, setStride] = useState(2);
  const [kind, setKind] = useState("max");
  const out = useMemo(() => {
    const ow = Math.floor((S - size) / stride) + 1;
    if (ow <= 0) return { data: new Float32Array(0), w: 0, h: 0 };
    const o = new Float32Array(ow * ow);
    for (let oy = 0; oy < ow; oy++) for (let ox = 0; ox < ow; ox++) {
      let m = -Infinity, s = 0;
      for (let ky = 0; ky < size; ky++) for (let kx = 0; kx < size; kx++) { const v = img[(oy * stride + ky) * S + ox * stride + kx]; m = Math.max(m, v); s += v; }
      o[oy * ow + ox] = kind === "max" ? m : s / (size * size);
    }
    return { data: o, w: ow, h: ow };
  }, [img, size, stride, kind]);
  return (
    <Box sx={{ display: "grid", gap: 1.5 }}>
      <Box sx={{ display: "flex", gap: 1.5, flexWrap: "wrap", alignItems: "center" }}>
        {picker}
        <TextField select label="Loại" value={kind} onChange={(e) => setKind(e.target.value)} sx={{ width: 150 }}><MenuItem value="max">Max pooling</MenuItem><MenuItem value="avg">Average pooling</MenuItem></TextField>
        <Num label="Cửa sổ" value={size} onChange={(v) => setSize(Math.min(16, Math.max(1, Math.round(v) || 1)))} min={1} max={16} width={90} />
        <Num label="Stride" value={stride} onChange={(v) => setStride(Math.min(16, Math.max(1, Math.round(v) || 1)))} min={1} max={16} width={90} />
      </Box>
      <Box sx={{ display: "flex", gap: 3, flexWrap: "wrap" }}><Gray data={img} w={S} h={S} title="Ảnh vào" /><Gray data={out.data} w={out.w} h={out.h} title={`${kind} pooling`} /></Box>
      <Alert severity="info" sx={{ py: 0 }}>Pooling không có tham số học. Số giá trị giảm {(S * S / Math.max(out.w * out.h, 1)).toFixed(1)} lần: {S}×{S} → {out.w}×{out.h}. Max pooling giữ đặc trưng mạnh nhất trong cửa sổ; average làm trơn.</Alert>
    </Box>
  );
}

/** Output size and receptive field of a stack of conv / pool layers. */
export function ReceptiveField() {
  const [input, setInput] = useState(224);
  const [layers, setLayers] = useState([{ k: 7, s: 2, p: 3 }, { k: 3, s: 2, p: 1 }, { k: 3, s: 1, p: 1 }, { k: 3, s: 2, p: 1 }]);
  let size = input, rf = 1, jump = 1;
  const rows = layers.map((l) => {
    size = Math.floor((size + 2 * l.p - l.k) / l.s) + 1;
    rf = rf + (l.k - 1) * jump;
    jump = jump * l.s;
    return { ...l, size, rf, jump };
  });
  const set = (i: number, key: "k" | "s" | "p", v: number) => setLayers((ls) => ls.map((l, j) => (j === i ? { ...l, [key]: Math.max(key === "p" ? 0 : 1, Math.round(v) || 0) } : l)));
  return (
    <Box>
      <Box sx={{ display: "flex", gap: 1.5, alignItems: "center", mb: 1 }}>
        <Num label="Ảnh vào (px)" value={input} onChange={setInput} min={8} max={2048} />
        <Button onClick={() => setLayers((l) => [...l, { k: 3, s: 1, p: 1 }])}>Thêm tầng</Button>
        <Button onClick={() => setLayers((l) => l.slice(0, -1))} disabled={layers.length <= 1}>Bớt tầng</Button>
      </Box>
      <Table size="small">
        <TableHead><TableRow><TableCell>Tầng</TableCell><TableCell>Kernel</TableCell><TableCell>Stride</TableCell><TableCell>Padding</TableCell><TableCell align="right">Kích thước ra</TableCell><TableCell align="right">Vùng nhìn (receptive field)</TableCell><TableCell align="right">Bước trên ảnh gốc</TableCell></TableRow></TableHead>
        <TableBody>
          {rows.map((r, i) => (
            <TableRow key={i}>
              <TableCell>{i + 1}</TableCell>
              {(["k", "s", "p"] as const).map((key) => <TableCell key={key}><input type="number" value={r[key]} onChange={(e) => set(i, key, Number(e.target.value))} style={{ width: 54, background: "transparent", color: "inherit", border: "1px solid rgba(128,128,128,0.5)", borderRadius: 4, padding: 3 }} /></TableCell>)}
              <TableCell align="right" sx={{ color: r.size <= 0 ? "error.main" : undefined }}>{r.size}×{r.size}</TableCell><TableCell align="right">{r.rf}×{r.rf} px</TableCell><TableCell align="right">{r.jump} px</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
      <Typography variant="caption" color="text.secondary">Mỗi giá trị ở tầng cuối "nhìn thấy" một vùng {rows[rows.length - 1].rf}×{rows[rows.length - 1].rf} px của ảnh gốc. Vật thể lớn hơn vùng này thì một neuron đơn lẻ không thấy trọn.</Typography>
    </Box>
  );
}

// ---- activation functions ----------------------------------------------------

const ACTS: Record<string, { f: (x: number) => number; d: (x: number) => number; note: string }> = {
  ReLU: { f: (x) => Math.max(0, x), d: (x) => (x > 0 ? 1 : 0), note: "Rẻ, không bão hoà ở phía dương. Phía âm đạo hàm bằng 0: neuron có thể 'chết' nếu luôn nhận đầu vào âm." },
  "Leaky ReLU": { f: (x) => (x > 0 ? x : 0.1 * x), d: (x) => (x > 0 ? 1 : 0.1), note: "Giữ một độ dốc nhỏ ở phía âm để neuron không chết hẳn." },
  Sigmoid: { f: (x) => 1 / (1 + Math.exp(-x)), d: (x) => { const s = 1 / (1 + Math.exp(-x)); return s * (1 - s); }, note: "Ra trong (0, 1). Đạo hàm lớn nhất chỉ 0.25 và gần 0 khi |x| lớn: nhiều tầng sigmoid nối nhau làm gradient biến mất." },
  Tanh: { f: Math.tanh, d: (x) => 1 - Math.tanh(x) ** 2, note: "Ra trong (−1, 1), đối xứng quanh 0. Vẫn bão hoà ở hai đầu." },
  "SiLU / Swish": { f: (x) => x / (1 + Math.exp(-x)), d: (x) => { const s = 1 / (1 + Math.exp(-x)); return s + x * s * (1 - s); }, note: "Trơn, hơi âm quanh x ≈ −1.3. Dùng trong EfficientNet và YOLO." },
  GELU: { f: (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3))), d: (x) => { const e = 1e-4; const g = (t: number) => 0.5 * t * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (t + 0.044715 * t ** 3))); return (g(x + e) - g(x - e)) / (2 * e); }, note: "Trơn như SiLU; mặc định trong Transformer (ViT, RT-DETR)." },
  "Hardswish": { f: (x) => x * Math.min(6, Math.max(0, x + 3)) / 6, d: (x) => (x < -3 ? 0 : x > 3 ? 1 : (2 * x + 3) / 6), note: "Xấp xỉ SiLU bằng phép tính rẻ, hợp với thiết bị nhúng (MobileNetV3)." },
};
export function ActivationPlayground() {
  const [name, setName] = useState("ReLU");
  const [x, setX] = useState(1);
  const a = ACTS[name];
  const data = useMemo(() => Array.from({ length: 121 }, (_, i) => { const t = -6 + i * 0.1; return { x: +t.toFixed(1), f: a.f(t), d: a.d(t) }; }), [name]);  // eslint-disable-line
  return (
    <Box sx={{ display: "grid", gap: 1 }}>
      <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap", alignItems: "center" }}>
        <TextField select label="Hàm kích hoạt" value={name} onChange={(e) => setName(e.target.value)} sx={{ width: 180 }}>{Object.keys(ACTS).map((k) => <MenuItem key={k} value={k}>{k}</MenuItem>)}</TextField>
        <Slide label="x" value={x} onChange={setX} min={-6} max={6} step={0.1} />
        <Typography sx={mono}>f(x) = {a.f(x).toFixed(4)} · f′(x) = {a.d(x).toFixed(4)}</Typography>
      </Box>
      <MetricChart data={data} xKey="x" xLabel="x" series={[{ key: "f", label: "f(x)" }, { key: "d", label: "đạo hàm f′(x)", dashed: true }]} height={240} />
      <Alert severity="info" sx={{ py: 0 }}>{a.note} Trong backprop, gradient đi qua tầng này bị nhân với f′(x).</Alert>
    </Box>
  );
}

// ---- gradient descent on a 2-D surface ---------------------------------------

const SURFACES: Record<string, { f: (x: number, y: number) => number; g: (x: number, y: number) => [number, number]; start: [number, number]; note: string }> = {
  "Thung lũng hẹp": { f: (x, y) => 0.5 * x * x + 10 * y * y, g: (x, y) => [x, 20 * y], start: [-4, 1.5], note: "Dốc theo y gấp 20 lần theo x. SGD thuần dao động ngang thung lũng; momentum và Adam đi thẳng hơn." },
  "Rosenbrock": { f: (x, y) => (1 - x) ** 2 + 5 * (y - x * x) ** 2, g: (x, y) => [-2 * (1 - x) - 20 * x * (y - x * x), 10 * (y - x * x)], start: [-1.5, 2], note: "Đáy cong hình quả chuối, cực tiểu tại (1, 1). Vào thung lũng thì dễ, đi dọc theo nó thì chậm." },
  "Yên ngựa": { f: (x, y) => x * x - y * y + 0.1 * y ** 4, g: (x, y) => [2 * x, -2 * y + 0.4 * y ** 3], start: [-3, 0.01], note: "Tại (0, 0) gradient bằng 0 nhưng không phải cực tiểu. Bắt đầu gần trục y = 0, SGD dừng lâu ở điểm yên ngựa." },
};
export function OptimizerPlayground() {
  const [surface, setSurface] = useState("Thung lũng hẹp");
  const [opt, setOpt] = useState("sgd");
  const [lr, setLr] = useState(0.05);
  const [steps, setSteps] = useState(60);
  const [beta, setBeta] = useState(0.9);
  const ref = useRef<HTMLCanvasElement>(null);
  const s = SURFACES[surface];
  const path = useMemo(() => {
    let [x, y] = s.start;
    let vx = 0, vy = 0, mx = 0, my = 0, sx = 0, sy = 0;
    const pts = [{ x, y, f: s.f(x, y) }];
    for (let t = 1; t <= steps; t++) {
      const [gx, gy] = s.g(x, y);
      if (opt === "sgd") { x -= lr * gx; y -= lr * gy; }
      else if (opt === "momentum") { vx = beta * vx + gx; vy = beta * vy + gy; x -= lr * vx; y -= lr * vy; }
      else { mx = 0.9 * mx + 0.1 * gx; my = 0.9 * my + 0.1 * gy; sx = 0.999 * sx + 0.001 * gx * gx; sy = 0.999 * sy + 0.001 * gy * gy;
        x -= lr * (mx / (1 - 0.9 ** t)) / (Math.sqrt(sx / (1 - 0.999 ** t)) + 1e-8); y -= lr * (my / (1 - 0.9 ** t)) / (Math.sqrt(sy / (1 - 0.999 ** t)) + 1e-8); }
      if (!isFinite(x) || !isFinite(y) || Math.abs(x) > 1e6 || Math.abs(y) > 1e6) { pts.push({ x, y, f: Infinity }); break; }
      pts.push({ x, y, f: s.f(x, y) });
    }
    return pts;
  }, [surface, opt, lr, steps, beta]);  // eslint-disable-line
  useEffect(() => {
    const c = ref.current; if (!c) return;
    const N = 220; c.width = c.height = N;
    const ctx = c.getContext("2d")!;
    const R = 5, toXY = (i: number) => -R + (2 * R * i) / (N - 1);
    const img = ctx.createImageData(N, N);
    let lo = Infinity, hi = -Infinity; const vals = new Float32Array(N * N);
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) { const v = Math.log1p(Math.max(0, s.f(toXY(i), -toXY(j)) + 8)); vals[j * N + i] = v; lo = Math.min(lo, v); hi = Math.max(hi, v); }
    for (let k = 0; k < N * N; k++) { const t = (vals[k] - lo) / (hi - lo); const band = Math.floor(t * 16) % 2 ? 0.92 : 1; img.data[4 * k] = (30 + 200 * t) * band; img.data[4 * k + 1] = (60 + 90 * (1 - t)) * band; img.data[4 * k + 2] = (140 * (1 - t) + 40) * band; img.data[4 * k + 3] = 255; }
    ctx.putImageData(img, 0, 0);
    const px = (x: number) => ((x + R) / (2 * R)) * (N - 1), py = (y: number) => ((-y + R) / (2 * R)) * (N - 1);
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.2; ctx.beginPath();
    path.forEach((p, i) => (i ? ctx.lineTo(px(p.x), py(p.y)) : ctx.moveTo(px(p.x), py(p.y)))); ctx.stroke();
    ctx.fillStyle = "#ffd740"; path.forEach((p) => { ctx.beginPath(); ctx.arc(px(p.x), py(p.y), 1.8, 0, 7); ctx.fill(); });
    ctx.fillStyle = "#69f0ae"; ctx.beginPath(); ctx.arc(px(s.start[0]), py(s.start[1]), 4, 0, 7); ctx.fill();
  }, [path, surface]);  // eslint-disable-line
  const last = path[path.length - 1];
  const diverged = !isFinite(last.f) || last.f > 1e6;
  return (
    <Box sx={{ display: "grid", gap: 1 }}>
      <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap", alignItems: "center" }}>
        <TextField select label="Mặt hàm mất mát" value={surface} onChange={(e) => setSurface(e.target.value)} sx={{ width: 170 }}>{Object.keys(SURFACES).map((k) => <MenuItem key={k} value={k}>{k}</MenuItem>)}</TextField>
        <TextField select label="Optimizer" value={opt} onChange={(e) => setOpt(e.target.value)} sx={{ width: 170 }}><MenuItem value="sgd">SGD</MenuItem><MenuItem value="momentum">SGD + momentum</MenuItem><MenuItem value="adam">Adam</MenuItem></TextField>
        <Slide label="Learning rate" value={lr} onChange={setLr} min={0.001} max={0.5} step={0.001} />
        {opt === "momentum" && <Slide label="Momentum" value={beta} onChange={setBeta} min={0} max={0.99} step={0.01} />}
        <Slide label="Số bước" value={steps} onChange={setSteps} min={5} max={300} step={5} />
      </Box>
      <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap" }}>
        <canvas ref={ref} style={{ width: 330, height: 330, borderRadius: 4 }} />
        <Box sx={{ flex: 1, minWidth: 280 }}>
          <MetricChart data={path.map((p, i) => ({ step: i, loss: isFinite(p.f) ? Math.max(p.f, 1e-9) : null }))} xKey="step" xLabel="bước" series={[{ key: "loss", label: "loss" }]} height={230} />
          <Alert severity={diverged ? "error" : "info"} sx={{ py: 0 }}>
            {diverged ? "Phân kỳ: learning rate quá lớn, mỗi bước nhảy qua đáy và xa dần." : `Sau ${path.length - 1} bước: loss = ${last.f.toFixed(4)} tại (${last.x.toFixed(2)}, ${last.y.toFixed(2)}).`} {s.note}
          </Alert>
        </Box>
      </Box>
    </Box>
  );
}

// ---- backpropagation on a tiny network ---------------------------------------

export function BackpropPlayground() {
  const [p, setP] = useState({ x: 1.5, t: 1.0, w1: 0.8, b1: -0.2, w2: -0.5, b2: 0.3 });
  const [lr, setLr] = useState(0.1);
  const z = p.w1 * p.x + p.b1, h = Math.max(0, z), y = p.w2 * h + p.b2, L = (y - p.t) ** 2;
  const dy = 2 * (y - p.t), dw2 = dy * h, db2 = dy, dh = dy * p.w2, dz = dh * (z > 0 ? 1 : 0), dw1 = dz * p.x, db1 = dz;
  const step = () => setP((q) => ({ ...q, w1: q.w1 - lr * dw1, b1: q.b1 - lr * db1, w2: q.w2 - lr * dw2, b2: q.b2 - lr * db2 }));
  const Node = ({ x, title, value, grad }: { x: number; title: string; value: number; grad: number }) => (
    <g transform={`translate(${x} 60)`}>
      <rect x={-52} y={-34} width={104} height={68} rx={8} fill="rgba(79,209,197,0.12)" stroke="#4fd1c5" />
      <text textAnchor="middle" y={-14} fontSize={12} fill="currentColor">{title}</text>
      <text textAnchor="middle" y={4} fontSize={13} fill="#4fd1c5" fontFamily="ui-monospace, monospace">{value.toFixed(3)}</text>
      <text textAnchor="middle" y={22} fontSize={12} fill="#f6ad55" fontFamily="ui-monospace, monospace">∂L = {grad.toFixed(3)}</text>
    </g>
  );
  return (
    <Box sx={{ display: "grid", gap: 1 }}>
      <Cols min={170} gap={1}>
        {(["x", "t", "w1", "b1", "w2", "b2"] as const).map((k) => <Slide key={k} label={{ x: "đầu vào x", t: "đích t", w1: "w₁", b1: "b₁", w2: "w₂", b2: "b₂" }[k]} value={p[k]} onChange={(v) => setP((q) => ({ ...q, [k]: v }))} min={-3} max={3} step={0.05} format={(v) => v.toFixed(2)} />)}
      </Cols>
      <Box sx={{ overflowX: "auto" }}>
        <svg viewBox="0 0 720 120" style={{ width: "100%", minWidth: 620, color: "inherit" }}>
          {[80, 220, 360, 500].map((x) => <line key={x} x1={x + 52} y1={60} x2={x + 88} y2={60} stroke="#8b949e" markerEnd="url(#arr)" />)}
          <defs><marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="#8b949e" /></marker></defs>
          <Node x={80} title="z = w₁·x + b₁" value={z} grad={dz} />
          <Node x={220} title="h = ReLU(z)" value={h} grad={dh} />
          <Node x={360} title="y = w₂·h + b₂" value={y} grad={dy} />
          <Node x={500} title="L = (y − t)²" value={L} grad={1} />
          <text x={600} y={50} fontSize={12} fill="#8b949e">xanh: giá trị (forward)</text><text x={600} y={70} fontSize={12} fill="#f6ad55">cam: gradient (backward)</text>
        </svg>
      </Box>
      <Box sx={{ ...mono, lineHeight: 1.7 }}>
        ∂L/∂y = 2(y − t) = {dy.toFixed(3)} &nbsp;→&nbsp; ∂L/∂w₂ = ∂L/∂y · h = {dw2.toFixed(3)}, ∂L/∂b₂ = {db2.toFixed(3)}<br />
        ∂L/∂h = ∂L/∂y · w₂ = {dh.toFixed(3)} &nbsp;→&nbsp; ∂L/∂z = ∂L/∂h · ReLU′(z) = {dh.toFixed(3)} · {z > 0 ? 1 : 0} = {dz.toFixed(3)}<br />
        ∂L/∂w₁ = ∂L/∂z · x = {dw1.toFixed(3)}, ∂L/∂b₁ = {db1.toFixed(3)}
      </Box>
      <Box sx={{ display: "flex", gap: 2, alignItems: "center", flexWrap: "wrap" }}>
        <Slide label="Learning rate" value={lr} onChange={setLr} min={0.01} max={1} step={0.01} />
        <Button variant="contained" onClick={step}>Một bước gradient descent</Button>
        <Typography variant="body2">Loss hiện tại: <b>{L.toFixed(4)}</b></Typography>
      </Box>
      {z <= 0 && <Alert severity="warning" sx={{ py: 0 }}>z ≤ 0 nên ReLU chặn gradient: ∂L/∂w₁ = ∂L/∂b₁ = 0. Tầng đầu không học được gì từ mẫu này — đây là hiện tượng "dead ReLU". Tăng b₁ để mở lại.</Alert>}
    </Box>
  );
}

// ---- loss functions ----------------------------------------------------------

export function LossPlayground() {
  const [p, setP] = useState(0.7);
  const [gamma, setGamma] = useState(2);
  const [smooth, setSmooth] = useState(0);
  const data = useMemo(() => Array.from({ length: 99 }, (_, i) => { const q = (i + 1) / 100; return { p: q, ce: -Math.log(q), focal: -((1 - q) ** gamma) * Math.log(q), mse: (1 - q) ** 2 }; }), [gamma]);
  const ce = -Math.log(p), focal = -((1 - p) ** gamma) * Math.log(p);
  const ls = -((1 - smooth) * Math.log(p) + smooth * Math.log(Math.max(1 - p, 1e-9)));
  return (
    <Box sx={{ display: "grid", gap: 1 }}>
      <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap" }}>
        <Slide label="Xác suất mô hình gán cho lớp đúng (p)" value={p} onChange={setP} min={0.01} max={0.99} step={0.01} />
        <Slide label="Focal γ" value={gamma} onChange={setGamma} min={0} max={5} step={0.5} />
        <Slide label="Label smoothing ε (2 lớp)" value={smooth} onChange={setSmooth} min={0} max={0.3} step={0.05} />
      </Box>
      <Cols min={150}>
        <Stat label="Cross-entropy" value={ce.toFixed(3)} hint="−log p" />
        <Stat label="Focal loss" value={focal.toFixed(3)} hint={`(1−p)^${gamma} · CE`} />
        <Stat label="CE + smoothing" value={ls.toFixed(3)} hint={`đích = ${(1 - smooth).toFixed(2)} / ${smooth.toFixed(2)}`} />
        <Stat label="MSE" value={((1 - p) ** 2).toFixed(3)} hint="(1 − p)²" />
      </Cols>
      <MetricChart data={data} xKey="p" xLabel="p (xác suất của lớp đúng)" yDomain={[0, 5]} series={[{ key: "ce", label: "cross-entropy" }, { key: "focal", label: `focal γ=${gamma}` }, { key: "mse", label: "MSE" }]} height={240} />
      <Alert severity="info" sx={{ py: 0 }}>Cross-entropy phạt rất nặng khi mô hình tự tin mà sai (p → 0). Focal loss giảm trọng số của mẫu đã dễ (p cao), nên mẫu khó và lớp hiếm chiếm phần lớn gradient. MSE gần như phẳng khi sai nặng, vì vậy ít dùng cho phân loại.</Alert>
    </Box>
  );
}

// ---- batch normalisation -----------------------------------------------------

export function BatchNormPlayground() {
  const [mean, setMean] = useState(4);
  const [std, setStd] = useState(3);
  const [gammaP, setGammaP] = useState(1);
  const [betaP, setBetaP] = useState(0);
  const { hist, m, s } = useMemo(() => {
    let seed = 7; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    const xs = Array.from({ length: 4000 }, () => mean + std * Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd()));
    const m = xs.reduce((a, b) => a + b, 0) / xs.length, s = Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / xs.length);
    const bins = Array.from({ length: 61 }, (_, i) => ({ x: +(-15 + i * 0.5).toFixed(1), before: 0, after: 0 }));
    const put = (v: number, key: "before" | "after") => { const i = Math.round((v + 15) / 0.5); if (i >= 0 && i < bins.length) bins[i][key]++; };
    xs.forEach((x) => { put(x, "before"); put(gammaP * ((x - m) / (s + 1e-5)) + betaP, "after"); });
    return { hist: bins, m, s };
  }, [mean, std, gammaP, betaP]);
  return (
    <Box sx={{ display: "grid", gap: 1 }}>
      <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap" }}>
        <Slide label="Trung bình của activation vào" value={mean} onChange={setMean} min={-8} max={8} step={0.5} />
        <Slide label="Độ lệch chuẩn vào" value={std} onChange={setStd} min={0.2} max={5} step={0.1} />
        <Slide label="γ (học được)" value={gammaP} onChange={setGammaP} min={0.1} max={3} step={0.1} />
        <Slide label="β (học được)" value={betaP} onChange={setBetaP} min={-4} max={4} step={0.5} />
      </Box>
      <MetricChart data={hist} xKey="x" xLabel="giá trị activation" series={[{ key: "before", label: `trước BatchNorm (μ=${m.toFixed(2)}, σ=${s.toFixed(2)})` }, { key: "after", label: "sau BatchNorm" }]} height={240} />
      <Alert severity="info" sx={{ py: 0 }}>y = γ · (x − μ_batch) / σ_batch + β. Dù phân bố vào trôi đi đâu, tầng sau luôn nhận phân bố có trung bình β và độ lệch γ. Khi suy luận, μ và σ là giá trị trung bình trượt đã lưu lúc huấn luyện — vì vậy batch quá nhỏ lúc train làm thống kê nhiễu.</Alert>
    </Box>
  );
}

// ---- IoU / NMS ----------------------------------------------------------------

export function IoUPlayground() {
  const [dx, setDx] = useState(40);
  const [dy, setDy] = useState(20);
  const [scale, setScale] = useState(1);
  const a = { x: 60, y: 50, w: 120, h: 100 };
  const b = { x: 60 + dx, y: 50 + dy, w: 120 * scale, h: 100 * scale };
  const iw = Math.max(0, Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)), ih = Math.max(0, Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y));
  const inter = iw * ih, union = a.w * a.h + b.w * b.h - inter, iou = inter / union;
  return (
    <Box sx={{ display: "flex", gap: 3, flexWrap: "wrap", alignItems: "center" }}>
      <svg viewBox="0 0 320 240" style={{ width: 320, background: "rgba(128,128,128,0.08)", borderRadius: 4 }}>
        <rect {...{ x: a.x, y: a.y, width: a.w, height: a.h }} fill="rgba(105,240,174,0.15)" stroke="#69f0ae" strokeWidth={2} />
        <rect {...{ x: b.x, y: b.y, width: b.w, height: b.h }} fill="rgba(255,82,82,0.15)" stroke="#ff5252" strokeWidth={2} />
        {inter > 0 && <rect x={Math.max(a.x, b.x)} y={Math.max(a.y, b.y)} width={iw} height={ih} fill="rgba(255,215,64,0.55)" />}
        <text x={a.x + 4} y={a.y - 5} fontSize={11} fill="#69f0ae">nhãn thật</text><text x={b.x + 4} y={b.y + b.h + 13} fontSize={11} fill="#ff5252">dự đoán</text>
      </svg>
      <Box sx={{ minWidth: 260, flex: 1 }}>
        <Slide label="Lệch ngang (px)" value={dx} onChange={setDx} min={-120} max={140} step={1} />
        <Slide label="Lệch dọc (px)" value={dy} onChange={setDy} min={-100} max={120} step={1} />
        <Slide label="Tỉ lệ kích thước" value={scale} onChange={setScale} min={0.3} max={1.8} step={0.05} />
        <Typography sx={{ fontSize: 22, fontWeight: 600 }}>IoU = {inter.toFixed(0)} / {union.toFixed(0)} = <Box component="span" sx={{ color: iou >= 0.5 ? "success.main" : "error.main" }}>{iou.toFixed(3)}</Box></Typography>
        <Typography variant="body2" color="text.secondary">
          {iou >= 0.5 ? "≥ 0.5: được tính là phát hiện đúng trong mAP50." : "< 0.5: bị tính là phát hiện sai (FP) và nhãn thật bị bỏ sót (FN) trong mAP50."}
          {" "}mAP50-95 lấy trung bình trên các ngưỡng 0.5, 0.55 … 0.95, nên đòi khung khít hơn. NMS dùng cùng phép đo này: hai dự đoán cùng lớp có IoU trên ngưỡng thì chỉ giữ cái tin cậy hơn.
        </Typography>
      </Box>
    </Box>
  );
}

// ---- quantization ------------------------------------------------------------

export function QuantizationPlayground() {
  const [bits, setBits] = useState(8);
  const [outlier, setOutlier] = useState(0);
  const [perc, setPerc] = useState(100);
  const r = useMemo(() => {
    let seed = 11; const rnd = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
    const w = Array.from({ length: 6000 }, () => 0.5 * Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd()));
    if (outlier > 0) w[0] = outlier;
    const sorted = [...w].map(Math.abs).sort((a, b) => a - b);
    const clip = sorted[Math.min(sorted.length - 1, Math.floor((perc / 100) * (sorted.length - 1)))];
    const levels = 2 ** (bits - 1) - 1, scale = clip / levels;
    let se = 0; const used = new Set<number>();
    const q = w.map((v) => { const k = Math.max(-levels, Math.min(levels, Math.round(v / scale))); used.add(k); se += (k * scale - v) ** 2; return k * scale; });
    const sig = w.reduce((a, b) => a + b * b, 0);
    const bins = Array.from({ length: 81 }, (_, i) => ({ x: +(-2 + i * 0.05).toFixed(2), fp32: 0, quant: 0 }));
    const put = (v: number, key: "fp32" | "quant") => { const i = Math.round((v + 2) / 0.05); if (i >= 0 && i < bins.length) bins[i][key]++; };
    w.forEach((v) => put(v, "fp32")); q.forEach((v) => put(v, "quant"));
    return { bins, mse: se / w.length, sqnr: 10 * Math.log10(sig / Math.max(se, 1e-20)), used: used.size, scale, clip };
  }, [bits, outlier, perc]);
  return (
    <Box sx={{ display: "grid", gap: 1 }}>
      <Box sx={{ display: "flex", gap: 2, flexWrap: "wrap" }}>
        <Slide label="Số bit" value={bits} onChange={setBits} min={2} max={16} step={1} />
        <Slide label="Một trọng số ngoại lai" value={outlier} onChange={setOutlier} min={0} max={20} step={1} format={(v) => (v ? String(v) : "không có")} />
        <Slide label="Ngưỡng cắt (percentile của |w|)" value={perc} onChange={setPerc} min={95} max={100} step={0.1} format={(v) => `${v.toFixed(1)}%`} />
      </Box>
      <Cols min={150}>
        <Stat label="Kích thước so với FP32" value={`${((bits / 32) * 100).toFixed(0)}%`} hint={`${bits} bit / trọng số`} />
        <Stat label="Bước lượng tử" value={r.scale.toExponential(2)} hint={`khoảng cắt ±${r.clip.toFixed(2)}`} />
        <Stat label="Mức thật sự dùng" value={`${r.used} / ${2 ** bits - 1}`} color={r.used < (2 ** bits) / 4 ? "warning.main" : undefined} />
        <Stat label="SQNR" value={`${r.sqnr.toFixed(1)} dB`} hint={`MSE ${r.mse.toExponential(2)}`} color={r.sqnr < 20 ? "error.main" : undefined} />
      </Cols>
      <MetricChart data={r.bins} xKey="x" xLabel="giá trị trọng số" series={[{ key: "fp32", label: "FP32" }, { key: "quant", label: `lượng tử ${bits} bit` }]} height={230} />
      <Alert severity="info" sx={{ py: 0 }}>Lượng tử đối xứng: w ≈ round(w / scale) · scale. Mỗi bit thêm vào cho khoảng 6 dB SQNR. Kéo "trọng số ngoại lai" lên: một giá trị lớn kéo giãn khoảng lượng tử, các trọng số còn lại dồn vào vài mức — hạ ngưỡng cắt xuống 99.9% để thấy vì sao calibration (chọn khoảng cắt) quan trọng với INT8.</Alert>
    </Box>
  );
}

// ---- overfitting (real training on the server) -------------------------------

export function OverfitPlayground({ onRun }: { onRun?: (note: string) => void }) {
  const [c, setC] = useState({ train_size: 100, width: 32, depth: 2, epochs: 60, lr: 0.01, weight_decay: 0, dropout: 0, augment: false, label_noise: 0 });
  const [runs, setRuns] = useState<{ label: string; res: any }[]>([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const run = async () => {
    setBusy(true); setError(null);
    try {
      const res = await api<any>("/api/learn/overfit", { json: c });
      const label = `${c.train_size} ảnh · rộng ${c.width} · ${c.depth} khối${c.weight_decay ? ` · wd ${c.weight_decay}` : ""}${c.dropout ? ` · dropout ${c.dropout}` : ""}${c.augment ? " · augment" : ""}${c.label_noise ? ` · nhiễu nhãn ${c.label_noise}` : ""}`;
      setRuns((r) => [...r.slice(-2), { label, res }]);
      onRun?.(`${label} → val ${fmt.pct(res.final.val_accuracy, 1)}, khoảng cách ${fmt.pct(res.gap, 1)}`);
    } catch (e: any) { setError(e.message); } finally { setBusy(false); }
  };
  const last = runs[runs.length - 1]?.res;
  const merged = useMemo(() => {
    const n = Math.max(0, ...runs.map((r) => r.res.history.length));
    return Array.from({ length: n }, (_, i) => Object.assign({ epoch: i + 1 }, ...runs.map((r, k) => (r.res.history[i] ? { [`t${k}`]: r.res.history[i].train_loss, [`v${k}`]: r.res.history[i].val_loss, [`ta${k}`]: r.res.history[i].train_accuracy, [`va${k}`]: r.res.history[i].val_accuracy } : {}))));
  }, [runs]);
  const colors = ["#63b3ed", "#f6ad55", "#4fd1c5"];
  return (
    <Box sx={{ display: "grid", gap: 1 }}>
      <Cols min={190} gap={1}>
        <Slide label="Số ảnh huấn luyện" value={c.train_size} onChange={(v) => setC({ ...c, train_size: v })} min={20} max={1200} step={20} />
        <Slide label="Độ rộng (kênh tầng đầu)" value={c.width} onChange={(v) => setC({ ...c, width: v })} min={2} max={64} step={2} />
        <Slide label="Số khối conv" value={c.depth} onChange={(v) => setC({ ...c, depth: v })} min={1} max={3} step={1} />
        <Slide label="Epoch" value={c.epochs} onChange={(v) => setC({ ...c, epochs: v })} min={5} max={150} step={5} />
        <Slide label="Weight decay" value={c.weight_decay} onChange={(v) => setC({ ...c, weight_decay: v })} min={0} max={0.05} step={0.001} />
        <Slide label="Dropout" value={c.dropout} onChange={(v) => setC({ ...c, dropout: v })} min={0} max={0.8} step={0.05} />
        <Slide label="Nhiễu nhãn (tỉ lệ nhãn sai)" value={c.label_noise} onChange={(v) => setC({ ...c, label_noise: v })} min={0} max={0.6} step={0.05} />
        <FormControlLabel control={<Checkbox checked={c.augment} onChange={(e) => setC({ ...c, augment: e.target.checked })} />} label="Augmentation (dịch 1 px + nhiễu)" />
      </Cols>
      <Box sx={{ display: "flex", gap: 1.5, alignItems: "center", flexWrap: "wrap" }}>
        <Button variant="contained" onClick={run} disabled={busy}>Huấn luyện thật</Button>
        <Button onClick={() => setRuns([])} disabled={!runs.length}>Xoá các lần chạy</Button>
        <Typography variant="caption" color="text.secondary">CNN nhỏ trên bộ chữ số viết tay 8×8 của scikit-learn (1 797 ảnh; 500 ảnh cố định để validation). Chạy trên CPU của máy chủ, vài giây. Ba lần chạy gần nhất được vẽ chồng để so sánh.</Typography>
      </Box>
      {busy && <LinearProgress />}
      {error && <Alert severity="error">{error}</Alert>}
      {last && (
        <>
          <Cols min={150}>
            <Stat label="Tham số" value={fmt.int(last.parameters)} hint={`${last.train_size} ảnh train`} />
            <Stat label="Train accuracy" value={fmt.pct(last.final.train_accuracy, 1)} hint={c.label_noise ? `trên nhãn sạch: ${fmt.pct(last.final.train_accuracy_clean, 1)}` : undefined} />
            <Stat label="Val accuracy" value={fmt.pct(last.final.val_accuracy, 1)} color="primary.main" />
            <Stat label="Khoảng cách train − val" value={fmt.pct(last.gap, 1)} color={last.gap > 0.08 ? "warning.main" : "success.main"} />
            <Stat label="Val loss thấp nhất" value={`epoch ${last.best_epoch}`} hint={`của ${last.history.length} · ${last.seconds} s`} />
          </Cols>
          <Cols min={400}>
            <Box><Typography variant="caption" color="text.secondary">Loss (liền: train · đứt: validation)</Typography>
              <MetricChart data={merged} series={runs.flatMap((r, k) => [{ key: `t${k}`, label: `train · ${r.label}`, color: colors[k] }, { key: `v${k}`, label: `val · ${r.label}`, color: colors[k], dashed: true }])} xLabel="epoch" height={300} /></Box>
            <Box><Typography variant="caption" color="text.secondary">Accuracy (liền: train · đứt: validation)</Typography>
              <MetricChart data={merged} percent series={runs.flatMap((r, k) => [{ key: `ta${k}`, label: `train · ${r.label}`, color: colors[k] }, { key: `va${k}`, label: `val · ${r.label}`, color: colors[k], dashed: true }])} xLabel="epoch" height={300} /></Box>
          </Cols>
        </>
      )}
    </Box>
  );
}
