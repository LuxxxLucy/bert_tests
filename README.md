# bert_tests

Latency of the tool-call guard candidates. Inputs are synthetic filler padded
to a target token length, so the numbers depend only on model, sequence length,
and batch, not on any dataset.

Candidates: ModernBERT (base, large) and mmBERT (small, base). ettin-17m and
two DeBERTa-v3 models are baselines for the length sweep.

## Benchmarks

```bash
./build.sh fetch                        # pre-fetch the models
./build.sh batch                        # model x input-composition x batch
./build.sh sweep                        # latency by input length, batch=1
```

`batch` (`scripts/bench_batch.py`) sweeps four input compositions

| config    | ~tokens | meaning                                    |
|-----------|--------:|--------------------------------------------|
| call      |      64 | the tool call (name + arguments) alone     |
| call+defs |     512 | the call plus the provided tool-def list   |
| concat    |    1024 | the 500-token request prepended to above   |
| req       |     512 | the request alone (a separate guard model) |

over batch sizes 2–7, and reports P50 ms per forward. `scripts/make_table_batch.py
results/<csv>` prints the table, including separate (`call+defs` + `req`) vs
concatenated (`concat`).

`sweep` (`scripts/bench.py`) is the batch-1 latency-by-length benchmark (64–8192
tokens); `scripts/make_table.py` renders it.

## Backend and device

Both benchmarks take `--backend onnx|torch` and `--device`:

- `--device gpu` (default): CUDA if present, else MPS (torch) / CoreML (onnx).
  It never runs on CPU silently; if no GPU is available it **crashes**.
- `--device cpu`: CPU on purpose.
- `--device cuda|mps|coreml`: a specific accelerator; crashes if unavailable.

On the target GPU host: `./build.sh batch --backend onnx` (needs `onnxruntime-gpu`)
or `--backend torch`. `--dry-run` uses a few iters for a quick smoke table.
