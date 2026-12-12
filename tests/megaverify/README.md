# MegaVerify examples

The example kernels of [MegaVerify](https://github.com/mlc-ai/TIRx-harness/blob/8aad4bf20700aa08f132ba23d77bdd6077312b5d/docs/components/tools.md#megaverify), the correctness checker for GPU kernels in TIRx Harness
(`tirx_harness.megaverify`): 95 kernels written in TIRx and decomposed into tasks and
links, each with its original code, its check configurations, its fault controls and its GPU comparison.

MegaVerify checks a kernel on given inputs. If the kernel passes on an input, it has no data race or deadlock in
any execution order on that input. On these kernels it found 50 bugs in the original code of 50 of them.

## Installation

MegaVerify runs on the CPU; no GPU is needed. It requires Linux, Python 3.12 or 3.13, and a Rust toolchain.
The examples live in TIRx-kernels, under `tests/megaverify`. Install TIRx Harness, which contains MegaVerify, then
this checkout of TIRx-kernels.

```bash
git clone https://github.com/mlc-ai/TIRx-kernels.git
cd TIRx-kernels
python -m pip install "tirx-harness @ git+https://github.com/mlc-ai/TIRx-harness.git@8aad4bf20700aa08f132ba23d77bdd6077312b5d"
python -m pip install -e .    # this checkout replaces the tirx-kernels release TIRx Harness installed
cd tests/megaverify
```

## Quick start

Check the example kernel, a small reduction with two planted bugs:

```bash
python examples/reduce.py                     # reports the bug
python examples/reduce.py --fix race value    # the fixed kernel passes
```

To check your own kernel, see [MegaVerify](https://github.com/mlc-ai/TIRx-harness/blob/8aad4bf20700aa08f132ba23d77bdd6077312b5d/docs/components/tools.md#megaverify) in the TIRx Harness
documentation and the decomposed kernels in `examples/`.

## Layout

| Path | Contents |
|---|---|
| `examples/<name>/` | One kernel: the decomposed program, its plan (which names the original in `tirx_kernels`), check configurations, fault controls and results (`report.csv`) |
| `examples/bugs.json` | The distinct bugs MegaVerify found in the original kernels, one per source family and root cause |
| `mvtools/` | The tools that run the examples |

## Running the examples

```bash
python -m mvtools.example check <name>|all     # every check configuration is clean
python -m mvtools.example faults <name>|all    # every fault control gives its expected verdict
python -m mvtools.example gpu <name> --local   # the program against the original on a GPU: results and time
python -m mvtools.example report <name>|all    # the latest results into examples/<name>/report.csv
```

## License

The examples are part of TIRx-kernels: see its [LICENSE](../../LICENSE). Each file's SPDX header names its terms.
