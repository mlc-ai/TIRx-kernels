# tests

The checker's own tests are in TIRx-harness (`tools/tests/analysis_tools/megaverify`). The tests here run the
examples and their tools:

```bash
python -m pytest tests -q --ignore=tests/examples   # the tools, the interpreter on examples, the contract controls
python -m pytest tests/examples -q                  # each example against its original on the GPU
```

| Directory | Contents |
|---|---|
| `examples/` | Each example against its original on the GPU (`test_examples.py`, each example's `gpu_test`, by default through `tools/compare.py`); checker frontiers and controls run through `python -m mvtools.example` |
| `rules/` | `test_impl_contract_controls.py`: one broken precondition of `TIRx-harness tools/docs/megaverify/impl-contracts.md` per case, on the examples |
| `interp/` | The interpreter on whole examples |
| `tools/` | The tests of `mvtools` (the acceptance tools: `python -m mvtools.example`) |

`mk` here is MegaVerify from TIRx-harness, imported as `from tirx_harness import megaverify as mk`.
