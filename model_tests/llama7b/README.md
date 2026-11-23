# Llama-2-7B fingerprint evaluation

We provide a checkpoint of **Llama-2-7B after blockwise MLP/attention pruning and recovery** for fingerprint evaluation. We prune 50% of MLP channels in eligible layers, cap attention pruning at 10% of heads, and protect the first three layers and the last layer.

Run from this folder:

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

The test samples one fingerprint pair 200 times and prints each similarity. Results are saved to `results/results.json` and `results/results.csv`.

Missing weights are downloaded automatically from the repository's GitHub Release. Private-repository access requires Git Credential Manager sign-in or `GITHUB_TOKEN`. Recorded sampling settings are in `manifest.json`; results may vary across runtimes.

Model licensing and attribution: [THIRD_PARTY.md](THIRD_PARTY.md).
