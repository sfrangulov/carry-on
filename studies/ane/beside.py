"""beside.py [TOKENS [TIMES]]: does the GPU read slower while the Neural Engine works beside it?
The engine reads the same text again and again; beside it another process runs the door product of a recurrent layer, 2048 -> 12288 for 512 tokens with 8 bits, on the Neural Engine: not at all, 4 in 10 of the time (what reading would ask of it), or without a pause. The Core ML part runs in uv's own environment."""
import json, subprocess, sys, threading, time
if sys.argv[1:2] == ["ane"]:
    import numpy as np, coremltools as ct, coremltools.optimize as cto
    from coremltools.converters.mil import Builder as mb
    T, I, O = 512, 2048, 12288; rng = np.random.default_rng(0); W = (rng.normal(size=(O, I, 1, 1)) * .02).astype(np.float16)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, I, 1, T), dtype=ct.converters.mil.mil.types.fp16)], opset_version=ct.target.macOS15)
    def prog(x): return mb.conv(x=x, weight=W, name="y")
    m = ct.convert(prog, compute_units=ct.ComputeUnit.CPU_AND_NE, minimum_deployment_target=ct.target.macOS15, compute_precision=ct.precision.FLOAT16)
    m = cto.coreml.linear_quantize_weights(m, cto.coreml.OptimizationConfig(cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", granularity="per_channel"))); m = ct.models.MLModel(m.get_spec(), weights_dir=m.weights_dir, compute_units=ct.ComputeUnit.CPU_AND_NE)
    x = rng.normal(size=(1, I, 1, T)).astype(np.float16); m.predict({"x": x}); duty = [0.0]; took = []
    def hear():
        for line in sys.stdin: print(json.dumps([len(took), float(np.median(took)) if took else 0]), flush=True); took.clear(); duty[0] = float(line)
        duty[0] = -1
    threading.Thread(target=hear, daemon=True).start(); print("ready", flush=True)
    while (d := duty[0]) >= 0:   # once a round: the other thread may set it to 0 at any moment
        if not d: time.sleep(.005); continue
        t = time.perf_counter(); m.predict({"x": x}); t = time.perf_counter() - t; took.append(t); time.sleep(t * (1 / d - 1))
    sys.exit()
sys.path.insert(0, __file__.rsplit("/", 3)[0])
import numpy as np, carry
from transformers import AutoTokenizer
n, times = (int(sys.argv[k]) if len(sys.argv) > k else v for k, v in ((1, 4096), (2, 4)))
p = subprocess.Popen(["uv", "run", "--offline", "--no-project", "--python", "3.13", "--with", "coremltools==9.0", "--with", "numpy", "python", __file__, "ane"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True); line = ""
while "ready" not in line: line = p.stdout.readline(); assert line, "no Core ML"
def set_(d): p.stdin.write(f"{d}\n"); p.stdin.flush(); return json.loads(p.stdout.readline())
def watts(): r = json.loads(subprocess.run(["macmon", "pipe", "-s", "1", "-i", "900"], capture_output=True, text=True).stdout.splitlines()[-1]); return [round(r[k], 1) for k in ("ane_power", "gpu_power", "cpu_power")]
e = carry.Engine(gb=3.0); tok = AutoTokenizer.from_pretrained(e.model_path); ids = tok.encode(open("core/core.mm").read())[:n]; e.read(ids, e.fresh())
D = (0, .4, 1); got = {d: [] for d in D}; ane = {d: [] for d in D}; power = {}
for k in range(times):
    for d in D[k % 3:] + D[:k % 3]:
        set_(d); w = []; h = threading.Timer(.8, lambda: w.append(watts())) if k == times - 1 else None; h and h.start()
        t = time.perf_counter(); e.read(ids, e.fresh()); got[d].append(time.perf_counter() - t); ane[d].append(set_(0)); h and h.join(); power[d] = w
p.stdin.close(); base = min(got[0])
for d in D: print(f"Neural Engine {d:3.0%}: reading {len(ids)} tokens best {min(got[d]):.2f} s ({min(got[d]) / base - 1:+.1%}), median {np.median(got[d]):.2f} | its product {1e3 * np.median([a[1] for a in ane[d]]):.1f} ms, {np.median([a[0] for a in ane[d]]):.0f} of them | W of the Neural Engine, GPU, CPU: {power[d]}")
