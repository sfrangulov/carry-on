"""How quick is the Neural Engine at the reading's biggest product, 2048 -> 8192 for 512 tokens (17 GFLOP; the GPU does it in 3.5 ms)? fp16 weights, 8 bits with one scale for an output row, and 4 bits in blocks of 64, as the model has them.
ane.py [OUTPUTS]: 8192 by default; 12288 is both products at the door of a recurrent layer, qkv and z, in one."""
import sys, time, json, subprocess, threading, numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
import coremltools.optimize as cto
T, I, O = 512, 2048, int(sys.argv[1]) if len(sys.argv) > 1 else 8192; rng = np.random.default_rng(0); W = (rng.normal(size=(O, I, 1, 1)) * .02).astype(np.float16)
@mb.program(input_specs=[mb.TensorSpec(shape=(1, I, 1, T), dtype=ct.converters.mil.mil.types.fp16)], opset_version=ct.target.macOS15)
def prog(x): return mb.conv(x=x, weight=W, name="y")
def make(units, bits):
    m = ct.convert(prog, compute_units=units, minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
    if bits == 4: m = cto.coreml.linear_quantize_weights(m, cto.coreml.OptimizationConfig(cto.coreml.OpLinearQuantizerConfig(mode="linear", dtype="uint4", granularity="per_block", block_size=64))); m = ct.models.MLModel(m.get_spec(), weights_dir=m.weights_dir, compute_units=units)
    if bits == 8: m = cto.coreml.linear_quantize_weights(m, cto.coreml.OptimizationConfig(cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel"))); m = ct.models.MLModel(m.get_spec(), weights_dir=m.weights_dir, compute_units=units)
    return m
def watts():
    p = subprocess.run(["macmon", "pipe", "-s", "2", "-i", "400"], capture_output=True, text=True).stdout.splitlines()[-1]; d = json.loads(p); return {k: round(d.get(k, 0), 1) for k in ("ane_power", "gpu_power", "cpu_power")}
x = (rng.normal(size=(1, I, 1, T))).astype(np.float16); true = None
for bits in (16, 8, 4):
    for name, u in (("ANE", ct.ComputeUnit.CPU_AND_NE), ("CPU", ct.ComputeUnit.CPU_ONLY)):
        try:
            t = time.time(); m = make(u, bits); y = m.predict({"x": x})["y"]; ready = time.time() - t; b = []; on = True
            def loop():
                while on: t = time.perf_counter(); m.predict({"x": x}); b.append(time.perf_counter() - t)
            th = threading.Thread(target=loop); th.start(); time.sleep(.5); w = watts(); on = False; th.join()
            if true is None: true = np.einsum("oi,it->ot", W[:64, :, 0, 0].astype(np.float64), x[0, :, 0].astype(np.float64))
            e = np.sqrt(((y[0, :64, 0] - true) ** 2).mean() / (true ** 2).mean()); print(f"{bits:2} bits on {name}: best {1000 * min(b):.2f} ms, median {1000 * np.median(b):.2f} | {w} | error {e:.1e} | ready in {ready:.1f} s", flush=True)
        except Exception as e: print(bits, name, type(e).__name__, str(e)[:200], flush=True)
