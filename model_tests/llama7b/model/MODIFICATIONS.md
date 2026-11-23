# Modified checkpoint notice

This is a modified Llama-2-7B checkpoint released for the Cambium experiments, not an unmodified upstream checkpoint.

Task fine-tuning, fingerprint embedding, blockwise structured pruning of MLP channels and coupled attention heads, and recovery fine-tuning.

The following checkpoint files contain modified weights, changed model structure/configuration, or the index describing the modified shards:

- `config.json`
- `flap_structure.json`
- `pytorch_model-00001-of-00005.bin`
- `pytorch_model-00002-of-00005.bin`
- `pytorch_model-00003-of-00005.bin`
- `pytorch_model-00004-of-00005.bin`
- `pytorch_model-00005-of-00005.bin`
- `pytorch_model.bin.index.json`

Each listed file is accompanied by a `.NOTICE` sidecar. Tokenizer assets are redistributed with the model under its upstream terms. Original upstream license text is retained in LICENSE.
