# LARS–NTB

Research code accompanying **Shared Sparse Semantic IDs for Autoregressive and Parallel Generative Recommendation**. The package builds LARS and LARS–NTB IDs from the same item embeddings, then exports both code tables for TIGER and three-position RPG.

## Environment

Use Python 3.11. The dependency files record the versions used in the experiment environment. Install the PyTorch build for your CPU or CUDA environment, then install the appropriate requirements from this directory.

```bash
python -m pip install -r requirements-encoder.txt
python -m unittest discover -s tests -v
```

For downstream training, also install `requirements-recommender.txt`. The encoder runs on CPU. The archived recommendation experiments used CUDA and FreeRec 0.9.7.

## Inputs

Each row of `embeddings.npy` must be a numeric embedding for the item with that zero-based ID. Supply `train.txt` as a TSV with integer `USER` and `ITEM` columns. Keep each user's chronological records contiguous. The training split contains neither validation nor test targets. For downstream experiments use the preprocessed FreeRec data directory with `Processed/<dataset>/` containing `train.txt`, `valid.txt`, `test.txt`, `item.txt`, and `schema.pkl`.

The archive profiles use the Beauty and Toys 550_LOU catalogues and the filtered MicroLens50K 550_LOU catalogue. Beauty and Toys use Sentence-T5-XL title, category, and brand features. MicroLens50K uses title features. This release expects precomputed embeddings and the preprocessed splits.

## Build semantic IDs

```bash
python -m lars_ntb --profile beauty-tiger \
  --embeddings data/beauty_embeddings.npy \
  --train data/Processed/Amazon2014Beauty_550_LOU/train.txt \
  --output outputs/beauty-tiger-s2025
```

Use `--dictionary-size K` without a profile for a custom catalogue. Use `--seed` for a matching dictionary/recommender seed, `--dictionary` to reuse a unit-normalized `K × d` NumPy dictionary, and `--solver-jobs` to set the CPU worker count.

1. Normalize the vectors and fit a spherical K-means dictionary for 20 iterations. The dictionary is fixed for coding. Lasso-LARS minimizes `0.5 · ||x − aD||² + λ · ||a||₁` and checks the endpoint against the full-dictionary KKT conditions.
2. Keep at most three coefficients with absolute value strictly above `ε`. Order them by decreasing absolute coefficient value, break ties by atom ID, and use `K` as PAD. The same atom has the same identity at every position.
3. NTB fixes the first position and only swaps the other two active atoms when their magnitude ratio is at least `ρ`. An item has weight `1 + n`, where `n` counts its occurrences from the second interaction onward in each user's complete training sequence. The algorithm scans ascending item IDs and accepts a swap only if it strictly reduces squared second-level branch loads. It stops after a sweep with no accepted swaps or after 30 sweeps.

The output contains `dictionary.npy`, `coefficients.npz`, `train_target_counts.npy`, `MANIFEST.json`, and one directory per method. Each method directory contains integer `codes.npy`, `META.json` for RPG, and `sid_vocab.json` for TIGER. TIGER's converter adds collision suffixes after the three semantic positions. The shared TIGER vocabulary is registered from `shared_capacity.json` for both methods. The output manifest captures file hashes, solver diagnostics, and the NTB objective before and after reordering.

## Recommender experiments

```bash
python train_recommender.py --profile beauty-tiger --method lars \
  --data-root data --encoding outputs/beauty-tiger-s2025 \
  --output outputs/beauty-tiger-s2025-lars --device 0
python train_recommender.py --profile beauty-tiger --method ntb \
  --data-root data --encoding outputs/beauty-tiger-s2025 \
  --output outputs/beauty-tiger-s2025-ntb --device 0
```

Use `--dry-run` to check the inputs and inspect the command. For RPG, first export SIDs with the corresponding `*-rpg` profile, then pass that profile and export directory to the same launcher. Each run uses its own output directory. TIGER uses the selected checkpoint's HR and NDCG in the FreeRec results. RPG writes `rpg_result.json`, with the main graph evaluation under `test.seeded_graph`.

| Profile | K | ε | Default seed | Search |
| --- | ---: | ---: | ---: | --- |
| `beauty-tiger` | 768 | 0.03 | 2025 | Ordinary beam 30 |
| `toys-tiger` | 512 | 1e-8 | 2025 | Ordinary beam 30 |
| `microlens-tiger` | 512 | 1e-8 | 0 | Constrained beam 20 |
| `beauty-rpg` | 768 | 1e-8 | 2025 | Seeded graph, width 30 |
| `toys-rpg` | 512 | 1e-8 | 2025 | Seeded graph, width 30 |
| `microlens-rpg` | 512 | 1e-8 | 4 | Seeded graph, width 20 |

All profiles default to `λ=0.05` and `ρ=0.8`. For the five-seed MicroLens50K TIGER comparison, encode and train both methods separately for seeds 0–4. For the Beauty RPG sensitivity experiment, use `--penalty` and `--rho` to vary one parameter at a time. The default RPG graph results use the original recommendation scores. The separate Beauty full-catalog prior-calibration study has its own protocol and result archive.

The launchers cover the LARS and LARS–NTB comparisons. The original splits and embeddings are needed to reproduce paper scores. See [PROVENANCE.md](PROVENANCE.md) for source correspondence and verification scope.
