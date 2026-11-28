# gutzwiller-cuda — agent guidance

C++/CUDA solver for time-dependent Gutzwiller dynamics of the Bose–Hubbard model.
A personal physics project, unrelated to the paragliding repos and not deployed.
`README.md` covers the physics, architecture decisions and validation ladder.

## Build

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/tdgw --selftest
```

- The default target is `sm_75` (RTX 2060). Pre-Turing GPUs need a CUDA 12.x toolkit:
  add `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=61`.
  Check which GPU and toolkit this machine has before building.
- Host-only checks need no CUDA: `g++ -O2 -std=c++17 tests/<file>.cpp`
- Python reference and analysis scripts (`reference/`, `analysis/`) run in `.venv`.

## Rules

- No GPU result counts until it passes the validation ladder in `README.md`.
- `reference/tdgw_reference.py` is the trusted oracle. Don't change it to make the
  solver agree with it.
- `tdgw.cu` has a host mirror used by `--selftest`, and `tests/` replicates it. Keep
  them in step when the numerics change.
- The production integrator is the split-step scheme. Read the "Integrator" section
  before proposing another.
- `reference/fieldio.py` defines the binary format shared with the solver. Change both
  sides together.
