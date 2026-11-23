from __future__ import annotations

import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from rank_fingerprint.config import load_config, resolve_path
from rank_fingerprint.construction import build_fingerprint_set
from rank_fingerprint.references import select_task_references
from rank_fingerprint.training import train_fingerprint
from rank_fingerprint.verification import query_fingerprint_pair, verify_response_batch


ROOT = Path(__file__).resolve().parents[1]


class TinyTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    all_special_ids = [0, 1, 2]

    def encode(self, text, add_special_tokens=False):
        values = [3 + (byte % 61) for byte in text.encode("utf-8")]
        return ([self.bos_token_id] if add_special_tokens else []) + values

    def decode(self, ids, skip_special_tokens=False):
        values = [int(value) for value in ids]
        if skip_special_tokens:
            values = [value for value in values if value not in self.all_special_ids]
        return " ".join(f"t{value}" for value in values)

    def __call__(self, text, return_tensors=None, add_special_tokens=True):
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        result = {
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }
        return result


class LoRALinear(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.weight = nn.Parameter(torch.eye(size), requires_grad=False)
        self.lora_A = nn.Parameter(torch.randn(2, size) * 0.02)
        self.lora_B = nn.Parameter(torch.randn(size, 2) * 0.02)

    def forward(self, inputs):
        return F.linear(inputs, self.weight) + F.linear(F.linear(inputs, self.lora_A), self.lora_B)


class TinyCausalLM(nn.Module):
    def __init__(self, vocab_size=64, hidden_size=8):
        super().__init__()
        torch.manual_seed(7)
        self.embedding = nn.Embedding(vocab_size, hidden_size)
        self.embedding.weight.requires_grad_(False)
        self.q_proj = LoRALinear(hidden_size)
        self.v_proj = LoRALinear(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=True)
        self.lm_head.weight.requires_grad_(False)
        self.lm_head.bias.requires_grad_(False)
        with torch.no_grad():
            self.lm_head.bias.copy_(torch.linspace(2.0, -2.0, vocab_size))
        self.generation_tokens = [3]

    def forward(self, input_ids, attention_mask=None, labels=None, use_cache=False):
        hidden = torch.tanh(self.q_proj(self.embedding(input_ids)) + self.v_proj(self.embedding(input_ids)))
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return SimpleNamespace(logits=logits, loss=loss)

    def generate(self, input_ids, **kwargs):
        continuation = torch.tensor(
            [self.generation_tokens], dtype=input_ids.dtype, device=input_ids.device
        )
        return torch.cat([input_ids, continuation], dim=1)


class HashEmbedder:
    def encode(self, texts, normalize_embeddings=True):
        vectors = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            vector = np.frombuffer(digest, dtype=np.uint8).astype(np.float32)[:16] + 1.0
            if normalize_embeddings:
                vector /= np.linalg.norm(vector)
            vectors.append(vector)
        return np.stack(vectors)


class RecordingHashEmbedder(HashEmbedder):
    def __init__(self):
        self.calls = []

    def encode(self, texts, normalize_embeddings=True):
        self.calls.append(list(texts))
        return super().encode(texts, normalize_embeddings=normalize_embeddings)


class PipelineSmokeTest(unittest.TestCase):
    def test_construction_reference_selection_and_training(self):
        config = load_config(ROOT / "configs" / "cambium_example.yaml")
        self.assertEqual(resolve_path(config, "artifacts/x"), ROOT / "artifacts" / "x")
        tokenizer = TinyTokenizer()
        model = TinyCausalLM()

        fingerprints = build_fingerprint_set(
            model, tokenizer, config["fingerprint"], int(config["seed"])
        )
        self.assertEqual(len(fingerprints), 100)
        self.assertEqual(len({row["fingerprint_pair_id"] for row in fingerprints}), 2)
        self.assertEqual(len({row["prompt"] for row in fingerprints}), 2)
        self.assertTrue(all(row["natural_response"] for row in fingerprints))
        self.assertTrue(
            all(row["target_tokens"][0] == row["natural_tokens"][0] for row in fingerprints)
        )
        self.assertTrue(all(10 <= rank <= 20 for rank in fingerprints[0]["token_ranks"][1:]))

        tasks = [{"id": f"task_{i:03d}", "text": f"C4 smoke document {i}"} for i in range(600)]
        selection_embedder = RecordingHashEmbedder()
        references = select_task_references(tasks, fingerprints, selection_embedder, 500)
        self.assertEqual(len(references), 1000)
        self.assertEqual(
            len({(row["fingerprint_pair_id"], row["id"]) for row in references}), 1000
        )
        pair_01 = next(row for row in fingerprints if row["fingerprint_pair_id"] == "pair_01")
        self.assertEqual(
            selection_embedder.calls[1][0],
            f"Prompt: {pair_01['prompt']}\nResponse: {pair_01['natural_response']}",
        )

        verification = verify_response_batch(
            [fingerprints[0]["target_response"], "unrelated response"],
            fingerprints[0]["target_response"],
            HashEmbedder(),
            threshold=0.99,
            required_passes=1,
        )
        self.assertTrue(verification["verified"])
        self.assertEqual(verification["pass_count"], 1)
        model.generation_tokens = fingerprints[0]["target_tokens"]
        queried = query_fingerprint_pair(
            model,
            tokenizer,
            fingerprints[0],
            HashEmbedder(),
            {
                "temperature": 1.0,
                "queries_per_pair": 2,
                "max_new_tokens": 10,
                "similarity_threshold": 0.99,
                "required_passes": 1,
            },
        )
        self.assertTrue(queried["verified"])
        self.assertEqual(queried["pass_count"], 2)

        smoke_config = copy.deepcopy(config)
        smoke_config["model"]["max_seq_length"] = 64
        smoke_config["training"]["epochs"] = 1
        smoke_config["training"]["gradient_accumulation_steps"] = 20
        before = model.q_proj.lora_A.detach().clone()
        smoke_references = (
            [row for row in references if row["fingerprint_pair_id"] == "pair_01"][:20]
            + [row for row in references if row["fingerprint_pair_id"] == "pair_02"][:20]
        )
        with tempfile.TemporaryDirectory() as directory:
            metrics = train_fingerprint(
                model,
                tokenizer,
                fingerprints,
                [{"prompt": "", "response": row["text"]} for row in tasks[:20]],
                smoke_references,
                smoke_config,
                metrics_path=Path(directory) / "metrics.jsonl",
            )
            self.assertTrue((Path(directory) / "metrics.jsonl").is_file())
        self.assertEqual(len(metrics), 5)
        self.assertTrue(all(row["alignment_applied"] for row in metrics))
        self.assertTrue(all(np.isfinite(row["alignment_penalty"]) for row in metrics))
        self.assertFalse(torch.equal(before, model.q_proj.lora_A.detach()))


if __name__ == "__main__":
    unittest.main()
