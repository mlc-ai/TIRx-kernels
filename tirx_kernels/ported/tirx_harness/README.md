# TIRx harness workloads

Each module exposes the SM107a candidate through the harness's `setup` interface. Setup prepares a callable for replay with the supplied device buffers. Use the matching task definitions from TIRx-harness (branch `ablation-rubin`) to supply inputs and validate outputs. The single-GPU modules' `run_test()` entry points execute the task's full suite.

| Module | Prepared operation |
| --- | --- |
| rubin_qsa_prefill | Project and pool keys, select blocks, apply sparse attention and return the cache update. |
| rubin_dsa_indexer | Score keys and return stable top-k indices and scores. |
| rubin_paged_decode | Compute paged split-KV attention and reduce its partial results. |
| rubin_dense_prefill | Compute causal or non-causal dense prefill with online softmax. |
| rubin_flash_next_tp4 | Experimental four-rank decode and MTP verification step. Full correctness qualification is pending. |

For Flash-Next, use a writable source checkout and build the device kernels with
`python -m tirx_kernels.ported.tirx_harness._flash_next_tp4.build` using CUDA 13.5 nvcc.
Make the harness benchmark package and its Flash-Next runtime dependencies importable.
For `run_test()`, set `TIRX_FLASH_FIXTURE`, `TIRX_FLASH_CHECKPOINT` and
`TIRX_FLASH_WEIGHT_LOADER` to the harness fixture directory, checkpoint directory
and model loader file respectively. Run from an allocation with four GPUs.
