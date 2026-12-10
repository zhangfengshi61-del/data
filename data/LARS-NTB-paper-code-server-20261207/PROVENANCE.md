# Source correspondence and verification

The release has a new encoder entry point and a common training launcher. The algorithm and trainer implementations come from the frozen experiment code listed below. Source paths are relative to the original experiment repository.

| Release code | Archived source | Release adaptation |
| --- | --- | --- |
| `lars_ntb/joint.py` | `LARS-Fixed-KMeans-20261029/joint.py` | Package imports and the fixed-dictionary subset used in the paper |
| `lars_ntb/solver.py`, `lean_lars.py`, `shared_solver_buffers.py` | Same-named files in `LARS-Fixed-KMeans-20261029/` | Package imports for the Lasso-LARS solver; numerical endpoint and KKT checks preserved |
| `lars_ntb/ordering.py` | `LARS-Fixed-KMeans-20261029/runs/20261104_sid_ntb_controller_r1/sid_ntb.py` and `LARS-NTB-P0-20261121-r1/prepare.py` | Three-position interface, training TSV validation, and explicit audit fields |
| `downstream/tiger/` | `LARS-Fixed-KMeans-20261029/{train_t5,converter}.py` | Archived ordinary-beam trainer and converter |
| `downstream/tiger_constrained/` | `TIGER/{train_t5,converter}.py` | Archived MicroLens50K constrained-beam trainer and converter |
| `downstream/with_shared_vocabulary.py` | `LARS-Fixed-KMeans-20261029/train_t5_equal_capacity.py` and `MicroLens50K-20261106/lars_ntb_t5.py` | One relative-path, hash-checked vocabulary loader |
| `downstream/rpg/rpg3_train.py` | `LARS-Parallel-20261118/rpg3_train.py` | Portable default data root, same trainer and ranking code |

Key source SHA-256 digests are retained for comparison with the archive.

| Archived source | SHA-256 |
| --- | --- |
| Fixed `joint.py` | `a211e0532b921281f8e3dbb33c6f1856fdedfbef69a8695f7afad8ceb4bfddb9` |
| Fixed `solver.py` | `1de2047643b1b2bc5f60920f292bedc45023ad7e5911150e35fb40d711debca8` |
| NTB controller `sid_ntb.py` | `807747a7a24c48582548ca88aa2f84b1c1b2f42d5ba5f54e09dd6be07d64248d` |
| P0 `prepare.py` | `8ab226f892bdd8775805833c4b660a0d72b0ff9791e670dc58e5e2755545efb0` |
| Ordinary-beam `train_t5.py` | `04bee18f7850c047a5f97a1ed9029171435c4712a4ab2bdc3a7111d38215976b` |
| Constrained-beam `train_t5.py` | `2175de88228fbee76781db53f2b90270a1752fb826ef2894c0837afbc62944c2` |
| Short-SID `rpg3_train.py` | `64822f899df86d51864aceaced0589d62b161e8eb783e504cc5f55e5337dbac7` |

The repository's upstream MIT notice is preserved in [licenses/RecBoard-MIT.txt](licenses/RecBoard-MIT.txt).

## Reproduction checks

The encoder replayed the frozen coefficients and training splits of the three P0 controls. Every original and reordered semantic ID matched its archived counterpart.

| Catalogue | Items | Reordered items | C₂ before | C₂ after |
| --- | ---: | ---: | ---: | ---: |
| Beauty | 12,101 | 545 | 7,674,613 | 7,272,509 |
| Toys | 11,924 | 656 | 5,016,326 | 4,563,940 |
| MicroLens50K | 14,079 | 671 | 8,692,963 | 8,043,569 |

The Beauty TIGER CLI also rebuilt the dictionary and sparse coefficients from the archive embeddings. Its 12,101 original IDs and 12,101 NTB IDs matched the frozen results. The maximum recorded KKT residual was `2.16e-15`. Five CPU tests passed, covering the Lasso solution on an orthogonal dictionary, stable SID selection, training-target counting, legal NTB swaps, and both export formats.

Both TIGER variants passed CPU forward and backward checks and a full-catalog item-ID round trip after collision resolution. The short-SID RPG passed a CPU forward and backward check using the Beauty RPG IDs. The archived 200-epoch GPU results remain the source for the paper's recommendation metrics.

## Version history

The source correspondence, replay checks and digests above refer to the [original December 7 release](https://github.com/zhangfengshi61-del/data/tree/3a551149f00c49b9a3be1b6186cd9745b9b2a8c9/data/LARS-NTB-paper-code-server-20261207), not new runs. Its original configuration remains available [at that commit](https://github.com/zhangfengshi61-del/data/blob/3a551149f00c49b9a3be1b6186cd9745b9b2a8c9/data/LARS-NTB-paper-code-server-20261207/configs/protocols.json).

The current release uses one set of configurable defaults aligned with the manuscript's stated numerical settings. No historical scores were changed or relabeled. Actual resolved run configurations, seed logs and checkpoints must be checked before asserting reproduction. The default PAD accounting, RPG graph-overlap rule and TIGER search variants preserve the original implementation unless explicitly overridden.
