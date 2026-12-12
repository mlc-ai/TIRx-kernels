# MegaVerify examples

These are the example kernels of [MegaVerify](https://github.com/Irfnfnkemed/TIRx-harness/blob/e73ebea3a007423de57395cd17a766bbfe55ca8c/docs/components/tools.md#megaverify), the correctness checker for GPU kernels in TIRx
Harness (`tirx_harness.megaverify`): 95 kernels written in TIRx and decomposed into tasks and links, each with its
original code, its check configurations, its fault controls and its GPU comparison.

MegaVerify checks the synchronization of GPU kernels, including megakernels whose CTAs signal each other through
global memory. It either reports a data race, a deadlock or a missing wait or fence, or guarantees there is none
on the checked input, under two assumptions that megakernels meet. How to check a kernel, the API and the checker's
design are in TIRx Harness:
[documentation](https://github.com/Irfnfnkemed/TIRx-harness/blob/e73ebea3a007423de57395cd17a766bbfe55ca8c/docs/components/tools.md#megaverify) and
[design](https://github.com/Irfnfnkemed/TIRx-harness/blob/e73ebea3a007423de57395cd17a766bbfe55ca8c/tools/docs/megaverify).

## Results

On 95 kernels, MegaVerify found 48 bugs in the original code of 50 of them. On an FP8 mixture-of-experts
megakernel, checking the whole kernel at once takes almost 30 minutes at 16 tokens, while MegaVerify stays under
2 minutes from 1 to 2,048 tokens. The lowered kernels are within ±3% of the originals' latency in 96% of the GPU
configurations. [Results](results/index.md) has the details.

## Start here

| Your task | Read |
|---|---|
| Install and run a first example | [Installation](installation.md) |
| See what MegaVerify found in the kernels | [Results](results/index.md) |

The workflow for adding kernels to `examples/` is in the repository:
[docs/development](https://github.com/mlc-ai/TIRx-kernels/tree/main/tests/megaverify/docs/development).

```{toctree}
:caption: Get started
:hidden:

installation
```

```{toctree}
:caption: Reference
:hidden:

results/index
```
