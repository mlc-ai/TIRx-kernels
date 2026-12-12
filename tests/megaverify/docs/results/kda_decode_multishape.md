# kda_decode_multishape

Original: `tirx_kernels/kda/kda_decode_multishape.py` (https://github.com/mlc-ai/TIRx-kernels, `5a2ea35c`). Decomposed kernel: [`examples/kda_decode_multishape/program.py`](https://github.com/mlc-ai/TIRx-kernels/blob/main/tests/megaverify/examples/kda_decode_multishape/program.py).

| | |
|---|---|
| Errors in the original | 2 |
| Warnings in the original | 0 |
| Launches checked | 25, slowest 11.6 s |

## Errors

### 1. clc per-warp stores: thread 0's TMA reloads a state stage warps 1-3's bulk stores still read

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.9.26.1 |

MegaVerify on the original code (launch `clc_t1_n8_warp`):

```text
Launcher take of v_4[0:8192] (W) cannot be supplied by the Launcher: bytes shared#3[4096, 16384) are W (1 live shares: 1 held by Tiles [Task "unit" item [3] of CTA 3], 0 returned by other threads, the rest given to links). A Launcher take may only reuse bytes the same threads returned; declare the synchronization between the returning and the taking threads as a link in Task "prefetch" item [135] of CTA 3
```

The original (−) and the repair (+):

```diff
- if False:
-     # Repair (plan.md)
+ if warp_auto:
+     # Repair (plan.md)
```

### 2. dyn rescan right after the units: flags written into tile B while thread 0's bulk stores read it

| Kind | PTX ISA |
|---|---|
| asynchronous operation not complete | §9.7.9.26.1 |

MegaVerify on the original code (launch `large_dyn_t4_first_rescan`):

```text
write of shared#0[16512, 16516) by warp 1 lane 0 in Task "copy_scan" item [2048] of CTA 0: no permission covers it (overlapping holds: none) [buffer v_4, warp 1 site 968 #5172]
```

The original (−) and the repair (+):

```diff
+ with txl.if_(tid == 0), txl.then_():
+     with txl.if_(first_copy):
+         with txl.then_():
+             # The stores' read share is the stage's only one: thread 0
+             # takes W, and the CTA barrier orders the rows' writes after it.
+             mk.take(l_store, warp, at=(0, "read"),
+                     owns=staging(1, True, PW) + staging(2, ck >= 2, PW))
+         with txl.else_():
+             txl.ptx.cp.async_.bulk.wait_group.read(0)
+ txl.ptx.bar.sync(txl.cast(0, "uint32"), txl.uint32(NT))
```
