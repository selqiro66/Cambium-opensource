# Qwen2.5-3B fingerprint evaluation

We provide a checkpoint of **Qwen2.5-3B after 30% joint MLP/attention pruning and recovery** for fingerprint evaluation. **Built with Qwen.** The joint pruning budget is 30% of removable MLP/attention parameters, with attention pruning capped at 10% of query heads.

Run from this folder:

```bash
pip install -r requirements.txt
python test_qwen_prune.py
```

Expected results:

| Metric | Expected result |
| --- | ---: |
| Evaluations | 200 |
| Mean response similarity | 0.96372915 |
| Successful detections | 188/200 |
| FSR | 94.00% |

The test samples one fingerprint pair 200 times and prints each similarity. Results are saved to `results/results.json` and `results/results.csv`.

Missing weights are downloaded automatically from the repository's GitHub Release. Private-repository access requires Git Credential Manager sign-in or `GITHUB_TOKEN`. Recorded sampling settings are in `manifest.json`; results may vary across runtimes.

Model licensing and attribution: [THIRD_PARTY.md](THIRD_PARTY.md).
