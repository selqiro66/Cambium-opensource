"""Load physically compact checkpoints using their saved per-layer structure."""
from pathlib import Path
from typing import Dict, Optional
import json
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, GenerationConfig, PreTrainedTokenizerFast

def load_tokenizer(model_name: str):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except (AttributeError, ValueError) as error:
        # Some compact Gemma checkpoints contain a legacy list-valued
        # extra_special_tokens field. Ignore that field while preserving the
        # saved tokenizer.json; compact checkpoints do not always retain the
        # SentencePiece model required by the slow-tokenizer path.
        if "Tokenizer class TokenizersBackend does not exist" in str(error):
            # Transformers 5 saved this generic class name. Load its exact
            # serialized tokenizer backend directly under Transformers 4.
            tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name, extra_special_tokens={})
        else:
            tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                use_fast=True,
                extra_special_tokens={},
            )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def _replace_linear_shape(module, in_features: int, out_features: int, bias: bool) -> None:
    """Resize an ``nn.Linear`` while preserving its current (often meta) device."""

    device = module.weight.device
    dtype = module.weight.dtype
    module.in_features = int(in_features)
    module.out_features = int(out_features)
    module.weight = torch.nn.Parameter(
        torch.empty((out_features, in_features), device=device, dtype=dtype)
    )
    if bias:
        module.bias = torch.nn.Parameter(torch.empty(out_features, device=device, dtype=dtype))
    else:
        module.register_parameter("bias", None)


def _apply_compact_structure_to_empty_model(model, structure: Dict) -> None:
    layers = model.model.layers
    if len(layers) != len(structure["layers"]):
        raise ValueError("Compact structure layer count does not match the model config.")
    for layer_idx, layer in enumerate(layers):
        spec = structure["layers"][str(layer_idx)]
        attn = layer.self_attn
        _replace_linear_shape(
            attn.q_proj,
            in_features=attn.q_proj.in_features,
            out_features=int(spec["q_out_features"]),
            bias=attn.q_proj.bias is not None,
        )
        if "k_out_features" in spec:
            _replace_linear_shape(
                attn.k_proj,
                in_features=attn.k_proj.in_features,
                out_features=int(spec["k_out_features"]),
                bias=attn.k_proj.bias is not None,
            )
        if "v_out_features" in spec:
            _replace_linear_shape(
                attn.v_proj,
                in_features=attn.v_proj.in_features,
                out_features=int(spec["v_out_features"]),
                bias=attn.v_proj.bias is not None,
            )
        _replace_linear_shape(
            attn.o_proj,
            in_features=int(spec["o_in_features"]),
            out_features=attn.o_proj.out_features,
            bias=bool(spec.get("o_proj_bias", True)),
        )
        if "num_query_heads" in spec:
            attn.num_heads = int(spec["num_query_heads"])
        if "num_key_value_heads" in spec:
            attn.num_key_value_heads = int(spec["num_key_value_heads"])
        attn.num_key_value_groups = int(spec["num_key_value_groups"])

        intermediate = int(spec["mlp_intermediate_size"])
        _replace_linear_shape(
            layer.mlp.gate_proj,
            in_features=layer.mlp.gate_proj.in_features,
            out_features=intermediate,
            bias=layer.mlp.gate_proj.bias is not None,
        )
        _replace_linear_shape(
            layer.mlp.up_proj,
            in_features=layer.mlp.up_proj.in_features,
            out_features=intermediate,
            bias=layer.mlp.up_proj.bias is not None,
        )
        _replace_linear_shape(
            layer.mlp.down_proj,
            in_features=intermediate,
            out_features=layer.mlp.down_proj.out_features,
            bias=bool(spec.get("down_proj_bias", True)),
        )
        layer.mlp.intermediate_size = intermediate


def _load_compact_structured_model(
    model_name: str,
    dtype: torch.dtype,
    trust_remote_code: bool,
    attn_implementation: Optional[str],
):
    """Load a physically compact, variable-width structured-pruning checkpoint."""

    from accelerate import dispatch_model, init_empty_weights, load_checkpoint_in_model

    structure_path = Path(model_name) / "flap_structure.json"
    with open(structure_path, "r", encoding="utf-8") as handle:
        structure = json.load(handle)
    config = AutoConfig.from_pretrained(model_name, trust_remote_code=trust_remote_code, local_files_only=True)
    if attn_implementation is not None:
        config._attn_implementation = attn_implementation
    with init_empty_weights():
        model = AutoModelForCausalLM.from_config(
            config,
            trust_remote_code=trust_remote_code,
            torch_dtype=dtype,
        )
        _apply_compact_structure_to_empty_model(model, structure)
        model.tie_weights()
    device_map = {"": 0} if torch.cuda.is_available() else {"": "cpu"}
    load_checkpoint_in_model(
        model,
        checkpoint=model_name,
        device_map=device_map,
        dtype=dtype,
    )
    # Qwen ties lm_head to embed_tokens; safetensors stores only one copy.
    # Recreate that alias after checkpoint materialization and before dispatch.
    model.tie_weights()
    model = dispatch_model(model, device_map=device_map)
    if (Path(model_name)/'generation_config.json').exists():
        model.generation_config = GenerationConfig.from_pretrained(model_name)
    tokenizer = load_tokenizer(model_name)
    return model, tokenizer

def load_compact_model(path):
    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    return _load_compact_structured_model(str(path), dtype, False, None)
