# Flash-Next TP4

Experimental decode and MTP verification step.

For Flash-Next, use a writable source checkout and build the device kernels with
`python -m tirx_kernels.flash_next._flash_next_tp4.build` using CUDA 13.5 nvcc.
Make the harness benchmark package and its Flash-Next runtime dependencies importable.
For `run_test()`, set `TIRX_FLASH_FIXTURE`, `TIRX_FLASH_CHECKPOINT` and
`TIRX_FLASH_WEIGHT_LOADER` to the harness fixture directory, checkpoint directory
and model loader file respectively. Run from an allocation with four GPUs.
