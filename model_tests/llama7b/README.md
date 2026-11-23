# Llama-2-7B fingerprint evaluation

We provide a checkpoint of **Llama-2-7B after blockwise MLP/attention pruning and recovery** for fingerprint evaluation. We prune 50% of MLP channels in eligible layers, cap attention pruning at 10% of heads, and protect the first three layers and the last layer. To test it, run from this folder:

```bash
pip install -r requirements.txt
python test_llama_prune.py
```

Expected results:

| Metric | Expected result |
| --- | ---: |
| Evaluations | 200 |
| Mean response similarity | 1.00000000 |
| Successful detections | 200/200 |
| FSR | 100.00% |

The evaluation queries one fingerprint pair 200 times and prints each similarity. Detailed results are saved to `results/results.json` and `results/results.csv`.



The recorded result was reproduced by fresh inference with this released checkpoint. It evaluates one unique fingerprint pair sampled 200 times with one seed, rather than the paper's two-pair, three-seed evaluation or its VSR trials. Runtime and sampling differences can affect a new run. These weights were produced by the experiment training pipeline; the revised Part 1 code has not been used to retrain these full-size models.

See [THIRD_PARTY.md](THIRD_PARTY.md) and [model/MODEL_LICENSE.md](model/MODEL_LICENSE.md) for model licensing and attribution.

On a fresh Git clone, the test command downloads missing weight files from the private checkpoints-v1 GitHub Release and verifies their checksums. Sign in through Git Credential Manager or set GITHUB_TOKEN with repository read access while the repository is private. Existing local weights are used directly.
