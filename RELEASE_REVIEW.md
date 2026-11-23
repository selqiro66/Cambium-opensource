# Pre-release review

Reviewed on 2026-11-23. This review covers the files in this release; it does not certify a publisher's upstream account access, organizational eligibility, or commercial authorization.

## Completed checks

- Unified documentation, evaluation output, and the canonical JSON metric as FSR (fingerprint success rate). `pass_rate` remains a compatibility alias in JSON reports.
- Re-ran the ten method tests and three checkpoint-download tests, including finite-difference verification of the consistency penalty and a real tiny Transformers Llama/PEFT LoRA training step with non-reentrant checkpointing. All passed. The unrelated legacy GPTQ backend in the validation environment was isolated in that dense-LoRA test, matching the experiment runner.
- Verified every asset checksum and byte count in all three model manifests. Original checkpoint/encoder weight hashes remain unchanged.
- Checked each model's standalone command with `--help` from outside its model folder.
- Checked all 200 saved predictions per checkpoint against the recorded experiment predictions, their sampling settings, mean similarities, and FSRs. The new FSR report field was verified at the acceptance boundary.
- Checked 84 local documentation links.
- Downloaded official license and use-policy texts and recorded their source URLs, retrieval date, and SHA-256 values. Added model-specific attribution, distribution terms, checkpoint modification notices, and per-file `.NOTICE` sidecars. Preserved upstream model cards already present in the release.

## Checkpoint evidence

| Checkpoint | Queries / unique pairs | Recorded and previously reproduced FSR | Mean similarity |
| --- | ---: | ---: | ---: |
| Gemma-2B | 200 / 1 | 196/200 (98%) | 0.98215315 |
| Qwen2.5-3B | 200 / 1 | 188/200 (94%) | 0.96372915 |
| Llama-2-7B | 200 / 1 | 200/200 (100%) | 1.00000000 |

Fresh inference had already reproduced these checkpoints' results. This review checked the saved evidence and file integrity; it did not repeat full-size inference or training. Part 2 checkpoints come from the experiment pipeline, not from a new run of the revised Part 1 implementation.

The released demonstrations use one pair and one seed per model. They do not reproduce the paper's complete two-pair, three-seed FSR evaluation, its VSR trials, or independently calibrated L5 conditions. The revised Part 1 has not completed a new full-size 7B training/merge/verification run.

## Licensing inventory

- Gemma: full Terms of Use, Prohibited Use Policy, required `Notice`, and incorporation of Section 3.2 use restrictions into the derivative's model distribution terms.
- Llama: full Llama 2 Community License, Acceptable Use Policy, and required `Notice`.
- Qwen: full Qwen Research License, required `Notice`, modification notices, and prominent **Built with Qwen** attribution. The model license grants non-commercial research/evaluation use; commercial use requires a separate license.
- Sentence encoder: retained model cards and the upstream Apache 2.0 license including attribution.

Code remains Apache-2.0 licensed. Those code terms do not replace the model licenses. [THIRD_PARTY.md](THIRD_PARTY.md) and [LICENSE_SOURCES.json](LICENSE_SOURCES.json) identify the relevant documents and official sources. The publisher remains responsible for complying with upstream access and distribution conditions; the file audit cannot determine those external facts.

## Repeat the checks

```bash
python -m unittest discover -s tests -v
python tools/audit_release.py
```

The offline audit writes [release_audit.json](release_audit.json). After intentionally changing model-folder code or documents, use `python tools/audit_release.py --refresh-manifests` to update their checksums; that command checks existing weight hashes before refreshing manifests. It does not generate an archive or publish anything.

Model weights are distributed as individual GitHub Release assets rather than ordinary Git or Git LFS objects. The three model folders include an on-demand downloader with SHA-256 verification and private-repository authentication support. Existing local weights are retained.
