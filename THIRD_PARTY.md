# Third-party assets

The repository's [Apache License 2.0](LICENSE) applies to its code. The bundled checkpoints and tokenizers retain their upstream model terms.

| Model folder | Distribution terms and notices |
| --- | --- |
| Gemma-2B | [Model terms](model_tests/gemma2b/model/MODEL_LICENSE.md), [notice and source inventory](model_tests/gemma2b/THIRD_PARTY.md) |
| Qwen2.5-3B | [Model terms](model_tests/qwen3b/model/MODEL_LICENSE.md), [notice and source inventory](model_tests/qwen3b/THIRD_PARTY.md) |
| Llama-2-7B | [Model terms](model_tests/llama7b/model/MODEL_LICENSE.md), [notice and source inventory](model_tests/llama7b/THIRD_PARTY.md) |

**Built with Qwen.** Qwen2.5-3B uses the Qwen Research License, which grants non-commercial research/evaluation use and requires a separate license for commercial use. It is not an Apache-licensed checkpoint.

Gemma's Section 3.2 use restrictions and Prohibited Use Policy are incorporated into the derivative's model terms. Llama's license and Acceptable Use Policy accompany its model assets. Required upstream attribution is retained in each `model/Notice` file. Changes to checkpoints are identified in `model/MODIFICATIONS.md` and `.NOTICE` sidecars next to the affected checkpoint files.

All three evaluation folders include `sentence-transformers/all-MiniLM-L6-v2`. Its upstream model card declares Apache 2.0; the model card and license, including upstream attribution, are retained in each `sentence_encoder/` directory. The sentence encoder was not fine-tuned for this release.

Official license sources are recorded with each model: [Gemma](model_tests/gemma2b/LICENSE_SOURCES.json), [Qwen](model_tests/qwen3b/LICENSE_SOURCES.json), and [Llama](model_tests/llama7b/LICENSE_SOURCES.json). Upstream license/policy files are preserved as downloaded. Markdown links inside those upstream copies are interpreted relative to their official source repositories; consult the recorded source URL for the original rendered page.

This release distributes experiment checkpoints, generated fingerprint data, and evaluation code. The Dolly/C4 task corpora used by the experiment or example workflow are not included. Adding or redistributing those datasets requires preserving their own terms and attribution.

