# MegaVerify examples

The example kernels of [MegaVerify](https://github.com/Irfnfnkemed/TIRx-harness/blob/e73ebea3a007423de57395cd17a766bbfe55ca8c/docs/components/tools.md#megaverify), the correctness checker for GPU kernels in TIRx Harness
(`tirx_harness.megaverify`): 95 kernels written in TIRx and decomposed into tasks and
links, each with its original code, its check configurations, its fault controls and its GPU comparison.

MegaVerify checks a kernel on given inputs. If the kernel passes on an input, it has no data race or deadlock in
any execution order on that input. On these kernels it found 48 bugs in the original code of 50 of them.

<p align="center">
  <img src="docs/_static/workflow.svg" alt="The MegaVerify workflow: decompose the kernel into tasks and links, check each task and each link, lower to native synchronization" width="860">
</p>

## Installation

MegaVerify runs on the CPU; no GPU is needed. It requires Linux, Python 3.12 or 3.13, and a Rust toolchain.
The examples live in TIRx-kernels, under `tests/megaverify`. Install TIRx Harness, which contains MegaVerify, then
this checkout of TIRx-kernels.

```bash
git clone https://github.com/mlc-ai/TIRx-kernels.git
cd TIRx-kernels
python -m pip install "tirx-harness @ git+https://github.com/Irfnfnkemed/TIRx-harness.git@e73ebea3a007423de57395cd17a766bbfe55ca8c"
python -m pip install -e .    # this checkout replaces the tirx-kernels release TIRx Harness installed
cd tests/megaverify
```

## Quick start

Check the example kernel, a small reduction with two planted bugs:

```bash
python examples/reduce.py                     # reports the bug
python examples/reduce.py --fix race value    # the fixed kernel passes
```

To check your own kernel, see [MegaVerify](https://github.com/Irfnfnkemed/TIRx-harness/blob/e73ebea3a007423de57395cd17a766bbfe55ca8c/docs/components/tools.md#megaverify) in the TIRx Harness
documentation and the decomposed kernels in `examples/`.

## Layout

| Path | Contents |
|---|---|
| `examples/<name>/` | One kernel: the decomposed program, its plan (which names the original in `tirx_kernels`), check configurations, fault controls and report |
| `mvtools/` | The acceptance tools (`python -m mvtools.example`); the examples import MegaVerify as `from tirx_harness import megaverify as mk` |
| `tests/` | The tests that run the examples and the tools |
| `docs/` | The results on the 95 kernels and the workflow for adding a kernel |

## Documentation

The documentation here covers the results on the 95 kernels and how to add a kernel; MegaVerify's own documentation
is part of TIRx Harness. Build it and open it in a browser:

```bash
python -m pip install furo matplotlib myst-parser sphinx
sphinx-build -b html docs docs/_build/html
python -m http.server 8000 -d docs/_build/html    # then open http://localhost:8000
```

See [docs/README.md](docs/README.md) for details.

## License

The examples are part of TIRx-kernels: see its [LICENSE](../../LICENSE). Each file's SPDX header names its terms.
