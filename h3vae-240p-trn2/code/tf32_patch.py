"""Enable true TF32 (fp32r) TensorE matmuls in NKI kernels.

NKI 0.7 rejects nl.tfloat32 operands in its MLIR verifier, but the BIR instruction format the backend
consumes supports it: a Matmult whose inputs are tagged dtype "float32r".  We let NKI compile the kernel
with ordinary fp32 operands and then re-tag the inputs of every Matmult in the generated BIR json.
Requires NKI_USE_COLZ=0 (plain json BIR) - set here.
"""
import json, os
os.environ["NKI_USE_COLZ"] = "0"
os.environ.setdefault("NKI_TRACE_CACHE_URL", "/var/tmp/nki-trace-cache-tf32")   # keep TF32 BIRs apart from the fp16 ones
import nki.compiler.driver as _drv

_orig = _drv.compile_mlir_to_bir
STATS = {"kernels": 0, "matmults": 0}


def _instrs(o):
    if isinstance(o, dict):
        if "opcode" in o:
            yield o
        for v in o.values():
            yield from _instrs(v)
    elif isinstance(o, list):
        for v in o:
            yield from _instrs(v)


def _retag_fn(j):
    """Matmult inputs -> float32r, and every instruction output that writes one of those buffers -> float32r
    (the backend requires the producers to round to FP32r)."""
    ins = list(_instrs(j))
    refs, n = set(), 0
    for o in ins:
        if o["opcode"] == "Matmult":
            n += 1
            for i in o.get("ins", []):
                if i.get("dtype") in ("float32", "float32r"):     # idempotent: the BIR json is cached on disk
                    i["dtype"] = "float32r"
                    refs.add(i.get("memref"))
            for t in o.get("outs", []):
                if t.get("dtype") == "float32r":
                    t["dtype"] = "float32"                         # PSUM accumulation is always fp32
    tagged = {}
    for o in ins:
        for t in o.get("outs", []):
            if t.get("memref") in refs and t.get("dtype") in ("float32", "float32r"):
                if o["opcode"] == "Matmult":      # a PSUM result is never an FP32r operand
                    raise RuntimeError(f"tf32_patch: matmult output aliases an FP32r operand buffer {t.get('memref')}")
                t["dtype"] = "float32r"
                tagged[o["opcode"]] = tagged.get(o["opcode"], 0) + 1
    if os.environ.get("H3_TF32_DEBUG"):
        readers = {}
        for o in ins:
            if o["opcode"] != "Matmult":
                for t in o.get("ins", []):
                    if t.get("memref") in refs:
                        readers[o["opcode"]] = readers.get(o["opcode"], 0) + 1
        print(f"[tf32_patch] matmults={n} operand_buffers={len(refs)} writers={tagged} other_readers={readers}", flush=True)
    return n


def _retag(j):
    # buffer names are only unique within one function (LNC=2 -> one function per physical core)
    return sum(_retag_fn(f) for f in j["functions"])


def _patched(*a, **k):
    bir = _orig(*a, **k)
    p = bir.kernel_json_path
    if os.environ.get("H3_TF32_DEBUG"):
        print("[tf32_patch] json", p, flush=True)
    j = json.load(open(p))
    n = _retag(j)
    # the BIR json lives in a cache dir shared by all worker processes: replace it atomically
    tmp = f"{p}.tf32.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(j, f)
    os.replace(tmp, p)
    STATS["kernels"] += 1; STATS["matmults"] += n
    return bir


if os.environ.get("H3_TF32", "1") == "1":
    _drv.compile_mlir_to_bir = _patched
