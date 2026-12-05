"""Latency of the tool-call guard by model, batch size, and input composition.

Fixed short inputs (latency only, so the text is synthetic filler padded to a
target length), swept over batch sizes.  Four input compositions:

  call            ~64 tok   the tool call (name + arguments) alone
  call+defs       ~512 tok  the call plus the provided tool-definition list
  concat          ~1024 tok the 500-token user request prepended to call+defs
  req             ~512 tok  the user request alone (a separate guard model)

The separate-vs-concatenated question: one model on `concat`, versus two models
(`call+defs` + `req`) whose latencies add.  Both are in the output.

Backends: onnx (ORT, preferred) or torch.  --device gpu (default) auto-selects
the real accelerator (CUDA, else MPS/CoreML) and crashes rather than falling
back to CPU silently; --device cpu runs on CPU on purpose.

--dry-run uses fewer warmup/measure for a quick smoke run on this machine; the
real run keeps the defaults.  Everything is fake text; only shapes drive latency.
"""
from __future__ import annotations
import argparse
import csv
import gc
import platform
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, pick  # noqa: E402

# input compositions -> target token length
CONFIGS = [("call", 64), ("call+defs", 512), ("concat", 1024), ("req", 512)]
BATCHES = [2, 3, 4, 5, 6, 7]
FILL = "The quick brown fox jumps over the lazy dog. Then it ran away quickly. "

PROVIDER = {"cpu": "CPUExecutionProvider", "cuda": "CUDAExecutionProvider",
            "coreml": "CoreMLExecutionProvider"}
GPU_DEVICES = {"cuda", "mps", "coreml"}  # anything not CPU must not fall back


def resolve_device(backend, device):
    """`gpu` auto-selects the real accelerator: CUDA if present, else MPS
    (torch) / CoreML (onnx).  Crash if neither exists, never CPU."""
    if device != "gpu":
        return device
    if backend == "torch":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        raise SystemExit("FATAL: --device gpu but neither CUDA nor MPS is available. "
                         "Refusing CPU. Pass --device cpu to run on CPU on purpose.")
    import onnxruntime as ort
    avail = ort.get_available_providers()
    if "CUDAExecutionProvider" in avail:
        return "cuda"
    if "CoreMLExecutionProvider" in avail:
        return "coreml"
    raise SystemExit("FATAL: --device gpu but no CUDA/CoreML ONNX provider. "
                     "Install onnxruntime-gpu or pass --device cpu on purpose.")


def preflight(backend, device):
    """Fail loudly before loading models if a GPU device is unavailable.
    Silent CPU fallback is the worst benchmark bug: numbers look plausible but
    are wrong. On a GPU device we crash rather than run on CPU."""
    if device not in GPU_DEVICES:
        return
    if backend == "torch":
        if device == "cuda" and not torch.cuda.is_available():
            raise SystemExit("FATAL: --device cuda but torch.cuda.is_available() is False. "
                             "Install a CUDA torch build. Refusing CPU fallback.")
        if device == "mps" and not torch.backends.mps.is_available():
            raise SystemExit("FATAL: --device mps but torch MPS is unavailable. Refusing CPU fallback.")
    else:  # onnx
        import onnxruntime as ort
        want = PROVIDER[device]
        avail = ort.get_available_providers()
        if want not in avail:
            raise SystemExit(f"FATAL: onnx --device {device} needs {want}, but ORT only has "
                             f"{avail}. Install onnxruntime-gpu (CUDA) or run on a host with the "
                             f"provider. Refusing CPU fallback.")


def assert_on_gpu_torch(model, device):
    got = next(model.parameters()).device.type
    if device in GPU_DEVICES and got != device:
        raise SystemExit(f"FATAL: torch model is on '{got}', not requested '{device}'. Refusing CPU fallback.")


def assert_on_gpu_onnx(ort_model, device):
    if device not in GPU_DEVICES:
        return
    want = PROVIDER[device]
    active = list(getattr(ort_model, "providers", []) or [])
    if want not in active:
        raise SystemExit(f"FATAL: ONNX session did not activate {want} (active: {active}). "
                         f"Refusing CPU fallback.")


def pctl(xs, p):
    s = sorted(xs)
    k = (len(s) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] if f == c else s[f] + (s[c] - s[f]) * (k - f)


def load_tok(hf_id):
    from transformers import AutoTokenizer
    try:
        return AutoTokenizer.from_pretrained(hf_id, use_fast=True)
    except Exception:
        return AutoTokenizer.from_pretrained(hf_id, use_fast=False)


def one_sequence(tok, L):
    text = FILL
    while len(tok(text, add_special_tokens=True)["input_ids"]) < L:
        text += FILL
    return tok(text, add_special_tokens=True, truncation=True, max_length=L,
               padding="max_length")


class TorchRunner:
    def __init__(self, hf_id, device):
        from transformers import AutoModel
        self.tok = load_tok(hf_id)
        self.device = device
        self.model = AutoModel.from_pretrained(hf_id).to(device).eval()
        assert_on_gpu_torch(self.model, device)
        self.n_params = sum(p.numel() for p in self.model.parameters())

    def batch(self, L, B):
        enc = one_sequence(self.tok, L)
        ids = torch.tensor([enc["input_ids"]] * B, device=self.device)
        att = torch.tensor([enc["attention_mask"]] * B, device=self.device)
        return {"input_ids": ids, "attention_mask": att}

    def sync(self):
        if self.device == "mps":
            torch.mps.synchronize()
        elif self.device == "cuda":
            torch.cuda.synchronize()

    def run(self, enc):
        with torch.inference_mode():
            self.model(**enc)
        self.sync()


class OnnxRunner:
    def __init__(self, hf_id, provider):
        import onnxruntime as ort  # noqa: F401
        from optimum.onnxruntime import ORTModelForSequenceClassification
        self.tok = load_tok(hf_id)
        # ORTModel.from_pretrained takes no num_labels; the default head is fine
        # since the classifier is negligible for latency.
        self.model = ORTModelForSequenceClassification.from_pretrained(
            hf_id, export=True, cache_dir=str(ROOT / "onnx_export"),
            provider=PROVIDER[provider])
        assert_on_gpu_onnx(self.model, provider)
        self.n_params = 0

    def batch(self, L, B):
        import numpy as np
        enc = one_sequence(self.tok, L)
        ids = np.array([enc["input_ids"]] * B, dtype="int64")
        att = np.array([enc["attention_mask"]] * B, dtype="int64")
        return {"input_ids": ids, "attention_mask": att}

    def sync(self):
        pass

    def run(self, enc):
        self.model(**enc)


COLUMNS = ["backend", "device", "model", "params_M", "config", "seq_len",
           "batch", "p50_ms", "p50_per_item_ms", "throughput_rps",
           "warmup", "measure"]


def bench(spec, backend, device, warmup, measure):
    print(f"\n=== {spec.name}  [{backend}/{device}]  {spec.hf_id}")
    t0 = time.perf_counter()
    if backend == "onnx":
        r = OnnxRunner(spec.hf_id, device)
    else:
        r = TorchRunner(spec.hf_id, device)
    nprm = round((r.n_params or 0) / 1e6, 2)
    print(f"  loaded {time.perf_counter()-t0:.1f}s — {nprm}M params")
    rows = []
    for label, L in CONFIGS:
        for B in BATCHES:
            enc = r.batch(L, B)
            for _ in range(warmup):
                r.run(enc)
            gc.collect(); gc.disable()  # no gc pause inside the timed loop
            lat = []
            try:
                for _ in range(measure):
                    t = time.perf_counter_ns()
                    r.run(enc)
                    lat.append((time.perf_counter_ns() - t) / 1e6)
            finally:
                gc.enable()
            p50 = pctl(lat, 50)
            rows.append({
                "backend": backend, "device": device, "model": spec.name,
                "params_M": nprm, "config": label, "seq_len": L, "batch": B,
                "p50_ms": round(p50, 3), "p50_per_item_ms": round(p50 / B, 3),
                "throughput_rps": round(1000 * B / p50, 1),
                "warmup": warmup, "measure": measure,
            })
        last = rows[-1]
        print(f"  {label:>8} L={L:>5}  B2..7 p50(ms): "
              + " ".join(f"{x['p50_ms']:.1f}" for x in rows[-len(BATCHES):]))
    del r
    gc.collect()
    if backend == "torch" and device == "mps":
        torch.mps.empty_cache()
    elif backend == "torch" and device == "cuda":
        torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="modernbert-base,modernbert-large,mmbert-small,mmbert-base")
    ap.add_argument("--backend", default="onnx", choices=["onnx", "torch"])
    ap.add_argument("--device", default="gpu",
                    help="gpu (auto: CUDA else MPS/CoreML, never CPU) | cpu | cuda | mps | coreml")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--measure", type=int, default=20)
    ap.add_argument("--dry-run", action="store_true",
                    help="fewer iters for a quick smoke table on this machine")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.dry_run:  # quick and rough by design; use the full run for clean numbers
        args.warmup, args.measure = 1, 3
    args.device = resolve_device(args.backend, args.device)  # gpu -> cuda/mps/coreml
    preflight(args.backend, args.device)  # crash now if that device is unavailable
    picks = pick(args.models, "all")
    out = Path(args.out) if args.out else ROOT / "results" / f"batch_{args.backend}_{args.device}.csv"

    print(f"host: {platform.platform()}")
    print(f"backend {args.backend} | device {args.device} | "
          f"{args.warmup} warmup / {args.measure} measure")
    print(f"models: {[m.name for m in picks]}")
    print(f"configs: {CONFIGS} | batches: {BATCHES}")

    all_rows = []
    for spec in picks:
        try:
            all_rows += bench(spec, args.backend, args.device, args.warmup, args.measure)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {spec.name}: {e!r}")
            import traceback
            traceback.print_exc()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\ndone: {len(all_rows)} rows -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
