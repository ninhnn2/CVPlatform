#!/usr/bin/env bash
# Build a TensorRT engine from the exported ONNX, on the machine that will run it
# (an engine is tied to the GPU and the TensorRT version it was built with).
#   ./build_engine.sh model.onnx [size=640] [fp16|fp32]   ->  safety-<size>-<precision>.engine
set -euo pipefail
ONNX="$1"; SIZE="${2:-640}"; PREC="${3:-fp16}"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
OUT="safety-${SIZE}-${PREC}.engine"
SHAPE="images:1x3x${SIZE}x${SIZE}"
FLAGS=()
[[ "$PREC" == fp16 ]] && FLAGS+=(--fp16)
"$TRTEXEC" --onnx="$ONNX" --saveEngine="$OUT" --minShapes="$SHAPE" --optShapes="$SHAPE" --maxShapes="$SHAPE" \
    "${FLAGS[@]}" > "build-${SIZE}-${PREC}.log" 2>&1 || { tail -20 "build-${SIZE}-${PREC}.log" >&2; exit 1; }
grep -E "Throughput|Latency: min|GPU Compute Time: min" "build-${SIZE}-${PREC}.log" | sed 's/^\[[^]]*\] \[I\] //'
ls -la "$OUT"
