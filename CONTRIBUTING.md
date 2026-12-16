# Contributing to QCC

Open a pull request against main. Include a focused regression test for changes
to cache layout, eviction or position handling. For GPU changes, report the GPU,
driver, Torch and Transformers versions, tensor shapes and precision.

Run the packaging checks from the repository root:

```sh
python tools/check_release.py
ruff check --select E9,F821,F822 qcc_transformer benchmarks tests tools
python -m build --wheel
```

On a development worker with Torch installed, install `pip install -e '.[hf,dev]'`
and run `python -m pytest tests`. Keep model weights, datasets, raw prompts and
machine paths outside the repository. Submit aggregate results with a command,
baseline, workload, sample count, memory accounting and timing boundaries.
Label simulation and estimates separately from wall-clock measurements.
