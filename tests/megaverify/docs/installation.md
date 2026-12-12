# Installation

## Install

MegaVerify runs on the CPU; no GPU is needed to check a kernel.

The examples live in TIRx-kernels, under `tests/megaverify`. Install TIRx Harness, which contains MegaVerify, then
this checkout of TIRx-kernels.

With Python 3.12 or 3.13 and a Rust toolchain (`cargo`):

```bash
git clone https://github.com/mlc-ai/TIRx-kernels.git
cd TIRx-kernels
python -m pip install "tirx-harness @ git+https://github.com/Irfnfnkemed/TIRx-harness.git@e73ebea3a007423de57395cd17a766bbfe55ca8c"
python -m pip install -e .    # this checkout replaces the tirx-kernels release TIRx Harness installed
cd tests/megaverify
```

This also installs TIRx, which the kernels are written in.

## Try it

```bash
python examples/reduce.py                     # prints: megaverify ERROR, and the accesses it rejects
python examples/reduce.py --fix race value    # prints: megaverify CLEAN, numerical: checked
```

The first run builds the checker (a few minutes); later runs reuse it.
