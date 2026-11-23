# Gemma-2B fingerprint evaluation

We provide a checkpoint of **Gemma-2B after 30% MLP pruning and recovery** for fingerprint evaluation. Gemma-2B uses a single KV head per layer. To preserve its attention structure and model performance, only MLP channels are pruned.

Run from this folder:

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

The test samples one fingerprint pair 200 times and prints each similarity. Results are saved to `results/results.json` and `results/results.csv`.

Missing weights are downloaded automatically from the repository's GitHub Release. Private-repository access requires Git Credential Manager sign-in or `GITHUB_TOKEN`. Recorded sampling settings are in `manifest.json`; results may vary across runtimes.

Model licensing and attribution: [THIRD_PARTY.md](THIRD_PARTY.md).
