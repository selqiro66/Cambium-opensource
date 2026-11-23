# Qwen2.5-3B fingerprint evaluation

**Built with Qwen.**

This folder contains the pruned model, matching fingerprint data, local sentence encoder, and complete evaluation code. It can be used independently.

## Run

Use Python 3.10+ and install a CUDA-compatible PyTorch build, then run from this folder:

```bash
pip install -r requirements.txt
python test_qwen_prune.py
```

The command loads the bundled checkpoint, generates 200 responses, prints each response similarity, and exports JSON and CSV results to `results/`. No model downloads or parent repository imports are needed.

## Expected result

| Metric | Expected result |
| --- | ---: |
| Evaluations | 200 |
| Mean response similarity | 0.96372915 |
| Successful detections | 188/200 |
| FSR | 94.00% |

The data repeats one unique prompt/target pair for 200 sampled generations. The reference run used seed 42, temperature 1, top-k 50, top-p 1, batch size 8, and 10 new tokens. Results can vary across runtimes. The validated runtime used PyTorch 2.11.0+cu128 and Transformers 4.54.1.

## Model and code

The checkpoint is Qwen2.5-3B after 30% joint Taylor MLP/attention pruning and recovery on 1,000 task examples for one epoch. The attention-pruning cap was 10% of query heads; 56 of 576 heads were removed. Total parameters decrease from 3,085,938,688 to 2,264,880,128. Pruning and recovery are already reflected in the checkpoint.

- `test_qwen_prune.py`: test entry point.
- `evaluation.py`: validate assets, load the model, generate responses, compute similarities, and export results.
- `compact.py`: restore the saved compact layer structure and load weights.
- `model/`, `fingerprints.jsonl`, `sentence_encoder/`: all inference and scoring assets.
- `manifest.json`: evaluation settings and asset checksums.
- `reference_result.json`: prior recorded results, provided for comparison.

Allow approximately 5 GB for assets plus runtime memory. CUDA is recommended; CPU inference uses float32 and is slower. See [THIRD_PARTY.md](THIRD_PARTY.md) for model notices.




The recorded result was reproduced by fresh inference with this released checkpoint. It evaluates one unique fingerprint pair sampled 200 times with one seed, rather than the paper's two-pair, three-seed evaluation or its VSR trials. Runtime and sampling differences can affect a new run. These weights were produced by the experiment training pipeline; the revised Part 1 code has not been used to retrain these full-size models.

See [THIRD_PARTY.md](THIRD_PARTY.md) and [model/MODEL_LICENSE.md](model/MODEL_LICENSE.md) for model licensing and attribution.

On a fresh Git clone, the test command downloads missing weight files from the private checkpoints-v1 GitHub Release and verifies their checksums. Sign in through Git Credential Manager or set GITHUB_TOKEN with repository read access while the repository is private. Existing local weights are used directly.
