# LARS–NTB

Research code accompanying **Shared Sparse Semantic IDs for Autoregressive and Parallel Generative Recommendation**. Encode shared sparse SIDs and train TIGER or adapted three-token RPG.

## Setup

Python 3.11. Install requirements-encoder.txt and run python -m unittest discover -s tests -v. For downstream training install requirements-recommender.txt and a suitable PyTorch build. Provide precomputed, zero-based item-aligned content embeddings and contiguous chronological training TSV (USER, ITEM). FreeRec data must contain Processed/<dataset>/{train.txt,valid.txt,test.txt,item.txt,schema.pkl}. Beauty/Toys use Sentence-T5-XL title/category/brand; MicroLens50K uses titles.

## Configurable profiles

Explicit CLI options override profile defaults; other trainer settings come from the selected YAML and trainer defaults. Profiles do not constrain hyperparameter searches.

- Default protocol v41: manuscript-aligned launch presets, not proof that historical reported scores were generated with these settings.
- Protocol archive: original December 7 profiles preserved verbatim in configs/protocols.archive.json. Older manifests without a protocol field must use archive.

| Profile | K | Epsilon | LR (both methods) | Search width |
| --- | ---: | ---: | ---: | ---: |
| beauty-tiger | 768 | 1e-8 | 5e-4 | 30 |
| toys-tiger | 768 | 1e-8 | 5e-4 | 30 |
| microlens-tiger | 768 | 1e-8 | 5e-4 | 30 |
| beauty-rpg | 768 | 1e-8 | 5e-4 | 30 |
| toys-rpg | 768 | 1e-8 | 2.5e-4 | 30 |
| microlens-rpg | 768 | 1e-8 | 2.5e-4 | 20 |

V41 defaults: lambda=0.05, rho=0.8, 20 K-means iterations, 30 NTB passes, 200 epochs, training/evaluation batch sizes 512/96. The manuscript does not fully specify search details: the V41 preset retains the historical TIGER search variant (ordinary for Beauty/Toys, constrained for MicroLens50K, also differing in precision) and RPG set-overlap weight 0.5 by default. Verify these against actual formal runs.

## Encode and train

```bash
python -m lars_ntb --protocol v41 --profile beauty-tiger --embeddings data/beauty_embeddings.npy --train data/Processed/Amazon2014Beauty_550_LOU/train.txt --seed 0 --output outputs/beauty-v41
```

Override --dictionary-size, --epsilon, --penalty, --rho, --ntb-passes, --kmeans-iterations, --solver-max-iter and --kkt-tolerance. Use --dictionary to reuse a unit-normalized K-by-d dictionary. For custom catalogs omit --profile and specify dictionary size.

LARS uses normalized embeddings, spherical K-means and fixed-dictionary Lasso-LARS; retain up to three coefficients by magnitude, with ties by atom ID. NTB fixes root/support and accepts only strict reductions in squared branch loads using full training next-item counts plus one. The default --pad-loads exclude matches the archived C2 convention: second-position PAD buckets are excluded. --pad-loads include adds those fixed buckets without changing legal swap decisions. Report C2 and relative reductions using the same convention. MANIFEST.json records resolved encoder settings, input/output hashes and PAD accounting.

```bash
for seed in 0 1 2 3 4; do
  for method in lars ntb; do
    python train_recommender.py --protocol v41 --profile beauty-tiger --method "$method" --data-root data --encoding outputs/beauty-v41 --seed "$seed" --output "outputs/beauty-v41-$method-s$seed" --device 0
  done
done
```

This example keeps the encoding fixed across training seeds; build each encoding separately if the formal experiment varies encoder seeds. Use matched settings and validation-based hyperparameter selection.

Training options: --lr, --beam, --seed, --epochs, --batch-size, --eval-batch-size, --tiger-search ordinary|constrained and --config (custom backbone YAML). RPG additionally supports --graph-overlap-weight (0 for position-only graph; 0.5 for extra shared PAD-excluded overlap), --graph-k, --graph-steps, --valid-variant. Historical checkpoint selection uses enum and main graph evaluation uses test.seeded_graph. Seeded graph starts from high-scoring roots represented by training-frequency maxima. Seeded small perturbations break ties. RPG outputs all four evaluation variants separately in rpg_result.json with evaluation denominators, hit counts, NDCG sums, collision metadata and checkpoint hash. With one target per user HR equals Recall.

Use --dry-run to inspect the launch record. Runs save launch.json (command, encoder configuration, split/dictionary/SID hashes, training seed, LR, width, YAML hash, Git revision/dirty flag if available) and an exact trainer_config.yaml snapshot. TIGER metrics remain in FreeRec outputs; raw TIGER predictions are not exported by this launcher. Original GPU logs, processed data and all external baseline implementations are not included. See PROVENANCE.md for archival verification scope.
