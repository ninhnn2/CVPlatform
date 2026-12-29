"""ONNX -> RKNN. Runs under the Python that has Rockchip's rknn-toolkit2, not under the platform's
own (the toolkit only exists for older Pythons), so it imports nothing from the platform.

    <toolkit python> convert.py spec.json

spec: onnx, out, target_platform, quantize, dataset (text file, one image per line), check
(.npy, uint8 NHWC RGB images; optional) and check_out (.npz, what the simulator returns for them).
"""
import json
import sys


def main(path):
    import numpy as np
    from rknn.api import RKNN
    with open(path) as f:
        spec = json.load(f)
    rknn = RKNN(verbose=False)

    def must(step, code):
        if code != 0:
            sys.exit("rknn-toolkit2: %s failed (code %s)" % (step, code))

    try:
        must("config", rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                                   target_platform=spec["target_platform"], optimization_level=3))
    except ValueError as exc:
        sys.exit("rknn-toolkit2: %s" % exc)
    must("load_onnx", rknn.load_onnx(spec["onnx"]))
    must("build", rknn.build(do_quantization=spec["quantize"], dataset=spec["dataset"] if spec["quantize"] else None))
    must("export_rknn", rknn.export_rknn(spec["out"]))
    if spec.get("check"):
        must("init_runtime (simulator)", rknn.init_runtime())
        images = np.load(spec["check"])
        runs = [rknn.inference(inputs=[im[None]], data_format=["nhwc"]) for im in images]
        np.savez(spec["check_out"], **{"o%d" % i: np.concatenate([r[i] for r in runs]) for i in range(len(runs[0]))})
    rknn.release()


if __name__ == "__main__":
    main(sys.argv[1])
