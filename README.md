# Cambium

Implementation of Cambium's fingerprinting workflow: construct fingerprint pairs, retrieve task references, embed fingerprints with a differentiable gradient-consistency penalty, and verify ownership from model responses.

- **Part 1 — Cambium method:** the method implementation and its runnable workflow.
- **Part 2 — Model tests:** self-contained folders containing released models, fingerprint data, and evaluation code.

## Installation

Use Python 3.10+ with a CUDA-compatible PyTorch build. From this directory:

```bash
pip install -e .
```

## Part 1: Cambium method

### 1. Construct fingerprint pairs

Starting from private prompts, query the original model's next-token distribution to construct target responses. Select the first token greedily, then sample subsequent tokens from a configured probability-rank window. Store the prompt, target response, and selected token information; replicate the resulting pairs for embedding training.

Candidate tokens containing ASCII or Unicode punctuation are excluded, including tokens that mix text and punctuation. Pure whitespace, special tokens, and invalid decoded pieces are also excluded; leading spaces attached to text are allowed. This filtering applies to both greedy and probability-rank selection.

**Code:** [`construction.py`](rank_fingerprint/construction.py), especially `generate_fingerprint_pair()` and `build_fingerprint_set()`. The command entry point is [`cli/build_fingerprint.py`](rank_fingerprint/cli/build_fingerprint.py).

**Output:** `artifacts/fingerprint_set.jsonl`.

### 2. Retrieve task references

Generate a natural response to each private prompt and use the prompt/response representation to retrieve semantically related task examples. Retrieve Top-K references separately for each fingerprint pair. These references supply the task direction used when embedding that pair.

**Code:** [`references.py`](rank_fingerprint/references.py), especially `select_task_references()`. The command entry point is [`cli/select_references.py`](rank_fingerprint/cli/select_references.py).

**Output:** `artifacts/task_references_500.jsonl`.

### 3. Embed fingerprints

Freeze the base model and train LoRA adapters on the attention and MLP projections. Compute the fingerprint and retrieved-reference gradients with respect to the Q/V LoRA parameters, retaining their computation graphs. Add the differentiable consistency penalty `1 - cos(g_fp, g_sub)` to the task and fingerprint losses, then differentiate the complete objective to update all trainable LoRA parameters. Merge the trained adapters into the base model to obtain the fingerprinted model.

The objective follows Equations (6)–(7): `L_total = L_task + fingerprint_weight * L_fp + beta_align * L_penalty`. As in the released Llama experiment, the example uses `beta_align=0.1`, computes the penalty on the last microbatch of each eight-microbatch accumulation group, and scales its weight by eight before accumulation normalization. Final gradients are detached only after differentiating the complete objective. Non-reentrant checkpointing and eager attention support the required second derivatives.

**Code:** [`training.py`](rank_fingerprint/training.py), especially `gradient_consistency_penalty()`, `cosine_alignment_penalty()`, and `train_fingerprint()`; [`modeling.py`](rank_fingerprint/modeling.py) handles adapter attachment and merging. The command entry points are [`cli/train.py`](rank_fingerprint/cli/train.py) and [`cli/merge.py`](rank_fingerprint/cli/merge.py).

**Outputs:** `outputs/fingerprint_lora/` and `outputs/fingerprinted_model/`.

### 4. Verify fingerprints

Query the model with the private prompts, encode the generated and target responses, and compare their semantic similarity. Aggregate repeated queries for each fingerprint pair to produce the ownership-verification result.

**Code:** [`verification.py`](rank_fingerprint/verification.py), especially `query_fingerprint_pair()` and `verify_response_batch()`. The command entry point is [`cli/verify.py`](rank_fingerprint/cli/verify.py).

**Output:** `outputs/verification_report.json`.

### Run the method

[`configs/cambium_example.yaml`](configs/cambium_example.yaml) supplies an example using Llama-2-7B and C4; set the model and data paths for your experiment. Access to that example checkpoint requires Hugging Face authorization. Replace the example private prompts before using the method for ownership verification.

```bash
# Prepare task data.
rankfp-prepare-c4 --config configs/cambium_example.yaml --train-count 5000 --valid-count 500

# Construct fingerprints and retrieve task references.
rankfp-build --config configs/cambium_example.yaml
rankfp-select --config configs/cambium_example.yaml

# Embed fingerprints and merge the trained adapters.
rankfp-train --config configs/cambium_example.yaml
rankfp-merge --config configs/cambium_example.yaml

# Verify the fingerprinted model.
rankfp-verify --config configs/cambium_example.yaml
```

Task-data preparation is implemented in [`cli/prepare_c4.py`](rank_fingerprint/cli/prepare_c4.py). Configuration loading and artifact validation are implemented in [`config.py`](rank_fingerprint/config.py) and [`cli/validate.py`](rank_fingerprint/cli/validate.py).

### Validation scope

The revised Part 1 training implementation has passed ten local tests, including finite-difference checks of the consistency-penalty gradient, a check that the penalty changes parameter updates, and a randomly initialized tiny Llama with real PEFT LoRA adapters and non-reentrant checkpointing. A complete 7B training, merge, and verification run has not been repeated with this revised implementation. The optional legacy GPTQ backend installed in the validation environment was disabled for the dense-LoRA integration test, as in the experiment runner.

The example uses two fingerprint pairs and per-pair Top-500 references. Its 3–4-token responses and punctuation filtering are implementation choices for this release. The checkpoints in Part 2 were produced by the experiment training pipeline, not retrained with this revised Part 1 code. The release does not claim an end-to-end reproduction of all experiments in the paper.

See [RELEASE_REVIEW.md](RELEASE_REVIEW.md) for the completed checks and their scope. Run `python -m unittest discover -s tests -v` and `python tools/audit_release.py` to repeat the method tests and offline release-file checks.

### Tips

We find that the number of tokens in a fingerprint response also matters for verification robustness. To help maintain robust verification, keep fingerprint responses short; we recommend fewer than five tokens. The example configuration constructs responses of 3–4 tokens, including the first token.

## Part 2: Model tests

In this part, we release checkpoints of models fingerprinted with Cambium and subsequently subjected to substantial pruning for public testing. Models differ in their original size and in the pruning severity and structures they can tolerate; the pruning setup for each checkpoint is described below. The paper defines L5 by post-recovery perplexity degradation, rather than by a fixed pruning ratio; these checkpoint demonstrations have not been independently calibrated to reproduce that level exactly.

**FSR (fingerprint success rate)** is the fraction of individual fingerprint queries that pass the similarity-based verification rule. The results below were reproduced by fresh inference with the bundled checkpoints. Each test samples one unique fingerprint pair 200 times with one seed. This differs from the paper's evaluation over two pairs and three seeds and does not measure its trial-level verification success rate (VSR). Results may vary across runtimes; sampling settings and the validated runtime are retained in each model folder.

Model weight files are distributed individually in the repository's `checkpoints-v1` GitHub Release. On a fresh clone, the test command downloads missing weights for the selected model and verifies their SHA-256 values before evaluation. While the repository is private, authenticate Git Credential Manager with an account that can read it, or set `GITHUB_TOKEN` with repository read access. Existing local model files are preserved. No model archive is required.

### Gemma-2B

Gemma-2B uses multi-query attention with a single KV head per layer. To preserve its attention structure and model performance, we apply 30% pruning to MLP channels only and leave attention unpruned.

We provide a checkpoint of **Gemma-2B after 30% MLP pruning and recovery** for fingerprint evaluation. To test it, run:

```bash
cd model_tests/gemma2b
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

### Qwen2.5-3B

**Built with Qwen.**

We provide a checkpoint of **Qwen2.5-3B after 30% joint MLP/attention pruning and recovery** for fingerprint evaluation. The joint pruning budget is 30% of removable MLP/attention parameters, with attention pruning capped at 10% of query heads. To test it, run:

```bash
cd model_tests/qwen3b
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

The evaluation queries one fingerprint pair 200 times and prints each similarity. Detailed results are saved to `results/results.json` and `results/results.csv`.

### Llama-2-7B

We provide a checkpoint of **Llama-2-7B after blockwise MLP/attention pruning and recovery** for fingerprint evaluation. We prune 50% of MLP channels in eligible layers, cap attention pruning at 10% of heads, and protect the first three layers and the last layer. To test it, run:

```bash
cd model_tests/llama7b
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

## License

Code is released under [Apache License 2.0](LICENSE). Model weights and tokenizer assets retain their respective upstream terms:

| Assets | License and notices |
| --- | --- |
| Gemma-2B | [Gemma Terms of Use and use restrictions](model_tests/gemma2b/model/MODEL_LICENSE.md) |
| Qwen2.5-3B | [Qwen Research License](model_tests/qwen3b/model/MODEL_LICENSE.md); non-commercial research/evaluation, with a separate license required for commercial use |
| Llama-2-7B | [Llama 2 Community License and Acceptable Use Policy](model_tests/llama7b/model/MODEL_LICENSE.md) |
| Sentence encoders | Apache 2.0; the upstream model card and attribution are retained in each `sentence_encoder/` folder |

The Apache code license does not override the model licenses. Each checkpoint includes its upstream license, required attribution, and modification notices. See [THIRD_PARTY.md](THIRD_PARTY.md) and [LICENSE_SOURCES.json](LICENSE_SOURCES.json) for the source inventory. These files document the distribution terms; they do not establish a publisher's separate access rights, organizational eligibility, or commercial permissions.





