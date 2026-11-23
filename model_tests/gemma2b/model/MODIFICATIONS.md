# Modified checkpoint notice

This is a modified Gemma-2B checkpoint released for the Cambium experiments, not an unmodified upstream checkpoint.

Task fine-tuning, fingerprint embedding, structural pruning of 30% of MLP channels, and recovery fine-tuning. Attention was not structurally pruned.

The following checkpoint files contain modified weights, changed model structure/configuration, or the index describing the modified shards:

- `config.json`
- `flap_structure.json`
- `pytorch_model-00001-of-00002.bin`
- `pytorch_model-00002-of-00002.bin`
- `pytorch_model.bin.index.json`

Each listed file is accompanied by a `.NOTICE` sidecar. Tokenizer assets are redistributed with the model under its upstream terms. Original upstream license text is retained in LICENSE.
