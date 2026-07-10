# AGENTS.md

## Cursor Cloud specific instructions

### What this repo is
`mamba_ssm` is a **CUDA-first PyTorch library** (Mamba / Mamba-2 state space models).
There is no server or GUI app — the "application" is the Python package plus example
scripts in `benchmarks/` and `evals/`. See `README.md` and `usage.md` for usage.

### Hardware reality in Cursor Cloud (important)
The Cloud VM has **no NVIDIA GPU and no CUDA toolchain**. Consequences:
- The compiled extension `selective_scan_cuda` (and the causal-conv1d / Triton kernels)
  **cannot be built or run** here. `mamba_ssm/__init__.py` does an unconditional
  `import selective_scan_cuda` (via `ops/selective_scan_interface.py`), so a plain
  `import mamba_ssm` fails with `ModuleNotFoundError: No module named 'selective_scan_cuda'`.
- The pytest suite (`tests/`) and the generation/benchmark scripts target `device="cuda"`
  and therefore **cannot pass on this VM**. `pytest --collect-only` fails at import for the
  same reason. This is an environment limitation, not a code bug — do not "fix" it.

### Dev environment
- A CPU-only virtualenv lives at `.venv/` (git-ignored). Activate it before doing anything:
  `source .venv/bin/activate`.
- The startup/update script installs CPU PyTorch + runtime deps and does an editable install
  with `MAMBA_SKIP_CUDA_BUILD=TRUE` (skips the CUDA compile). `MAMBA_SKIP_CUDA_BUILD=TRUE` is
  **required** for any `pip install`/`pip install -e .` of this package on a GPU-less box;
  without it, `setup.py` tries to compile the `.cu` sources and fails (no `nvcc`).

### What you CAN run on CPU (core functionality)
The repo ships pure-PyTorch reference implementations used as ground truth by the tests.
They run on CPU once the missing CUDA extension import is stubbed:
```python
import sys, types
sys.modules["selective_scan_cuda"] = types.ModuleType("selective_scan_cuda")  # only needed on GPU-less boxes
from mamba_ssm.ops.selective_scan_interface import selective_scan_ref   # Mamba-1 core (Algorithm 2)
from mamba_ssm.modules.ssd_minimal import ssd_minimal_discrete          # Mamba-2 core (SSD, Listing 1)
```
Both compute forward + backward correctly on CPU. This is the recommended way to smoke-test
model math without a GPU.

### Lint / test / build quick reference
- Lint: no linter is configured. Use `python -m compileall mamba_ssm` as a syntax smoke check.
- Test: `pytest` requires a GPU (see above); it will not pass on this VM.
- Build: on a GPU host, `pip install .` builds `selective_scan_cuda`; on this VM use the
  `MAMBA_SKIP_CUDA_BUILD=TRUE` editable install only.
