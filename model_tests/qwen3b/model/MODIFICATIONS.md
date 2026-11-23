# Modified checkpoint notice

This is a modified Qwen2.5-3B checkpoint released for the Cambium experiments, not an unmodified upstream checkpoint.

Fingerprint embedding into the task checkpoint, joint Taylor MLP/attention structural pruning, and recovery fine-tuning.

The following checkpoint files contain modified weights, changed model structure/configuration, or the index describing the modified shards:

- `config.json`
- `flap_structure.json`
- `pytorch_model-00001-of-00003.bin`
- `pytorch_model-00002-of-00003.bin`
- `pytorch_model-00003-of-00003.bin`
- `pytorch_model.bin.index.json`

Each listed file is accompanied by a `.NOTICE` sidecar. Tokenizer assets are redistributed with the model under its upstream terms. Original upstream license text is retained in LICENSE.
