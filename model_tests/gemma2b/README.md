# Gemma-2B fingerprint evaluation

Gemma-2B uses multi-query attention with a single KV head per layer. To preserve its attention structure and model performance, we apply 30% pruning to MLP channels only and leave attention unpruned.

We provide a checkpoint of **Gemma-2B after 30% MLP pruning and recovery** for fingerprint evaluation. To test it, run from this folder:

```bash
pip install -r requirements.txt
python test_gemma_prune.py
```

Expected results:

| Metric | Expected result |
| --- | ---: |
| Evaluations | 200 |
| Mean response similarity | 0.98215315 |
| Successful detections | 196/200 |
| FSR | 98.00% |

The evaluation queries one fingerprint pair 200 times and prints each similarity. Detailed results are saved to `results/results.json` and `results/results.csv`.




The recorded result was reproduced by fresh inference with this released checkpoint. It evaluates one unique fingerprint pair sampled 200 times with one seed, rather than the paper's two-pair, three-seed evaluation or its VSR trials. Runtime and sampling differences can affect a new run. These weights were produced by the experiment training pipeline; the revised Part 1 code has not been used to retrain these full-size models.

See [THIRD_PARTY.md](THIRD_PARTY.md) and [model/MODEL_LICENSE.md](model/MODEL_LICENSE.md) for model licensing and attribution.

On a fresh Git clone, the test command downloads missing weight files from the private checkpoints-v1 GitHub Release and verifies their checksums. Sign in through Git Credential Manager or set GITHUB_TOKEN with repository read access while the repository is private. Existing local weights are used directly.
