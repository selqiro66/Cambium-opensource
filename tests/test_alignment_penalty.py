import copy
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from rank_fingerprint.config import load_config, validate_method_config
from rank_fingerprint.training import (
    alignment_named_parameters, gradient_consistency_penalty, train_fingerprint,
)
from tests.test_smoke_pipeline import LoRALinear, TinyCausalLM, TinyTokenizer


class AlignmentPenaltyTest(unittest.TestCase):
    def config(self):
        config = load_config(Path(__file__).resolve().parents[1] / 'configs/cambium_example.yaml')
        config['training'].update(epochs=1, gradient_accumulation_steps=1, learning_rate=0.01, max_grad_norm=1000.0)
        return config

    def test_penalty_derivative_matches_finite_differences(self):
        # The derivative must include the dependence of BOTH gradient vectors on
        # the parameters. Detaching either vector fails this numerical check.
        parameter = torch.tensor([0.8, -0.4], dtype=torch.float64, requires_grad=True)
        fp_loss = 0.5 * (parameter[0] ** 2 + 2 * parameter[1] ** 2)
        reference_loss = 0.5 * (3 * parameter[0] ** 2 + parameter[1] ** 2)
        penalty = gradient_consistency_penalty(fp_loss, reference_loss, [parameter])
        actual = torch.autograd.grad(penalty, parameter)[0].numpy()

        def objective(value):
            g_fp = value * np.array([1.0, 2.0])
            g_sub = value * np.array([3.0, 1.0])
            return 1 - np.dot(g_fp, g_sub) / (np.linalg.norm(g_fp) * np.linalg.norm(g_sub) + 1e-12)

        point = parameter.detach().numpy()
        expected = []
        for index in range(2):
            delta = np.zeros(2)
            delta[index] = 1e-5
            expected.append((objective(point + delta) - objective(point - delta)) / 2e-5)
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertGreater(np.linalg.norm(actual), 0.01)

    def test_selection_only_includes_qv_lora(self):
        model = TinyCausalLM()
        model.o_proj = LoRALinear(8)
        names = [name for name, _ in alignment_named_parameters(model, ['q_proj', 'v_proj'])]
        self.assertEqual(len(names), 4)
        self.assertTrue(all('q_proj.' in name or 'v_proj.' in name for name in names))
        model.v_proj.lora_A.requires_grad_(False)
        model.v_proj.lora_B.requires_grad_(False)
        with self.assertRaisesRegex(ValueError, 'v_proj'):
            alignment_named_parameters(model, ['q_proj', 'v_proj'])

    def test_disconnected_penalty_fails(self):
        parameter = torch.tensor([1., 2.], requires_grad=True)
        other = torch.tensor([2., 3.], requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, 'disconnected'):
            gradient_consistency_penalty(other.square().sum(), parameter.square().sum(), [parameter])

    def run_training(self, config, row_count=1):
        model = TinyCausalLM()
        fingerprints = [dict(prompt='owner', target_tokens=[4, 5, 6], fingerprint_pair_id='pair_01') for _ in range(row_count)]
        tasks = [dict(prompt='task', response='ordinary')]
        references = [dict(prompt='reference', response='context', fingerprint_pair_id='pair_01')]
        # SGD exposes magnitude changes in the objective gradient directly.
        with patch('rank_fingerprint.training.torch.optim.AdamW', torch.optim.SGD):
            metrics = train_fingerprint(model, TinyTokenizer(), fingerprints, tasks, references, config)
        return model, metrics

    def test_penalty_changes_actual_parameter_update(self):
        config = self.config()
        without = copy.deepcopy(config)
        without['training']['beta_align'] = 0.0
        base_model, _ = self.run_training(without)
        aligned_model, metrics = self.run_training(config)
        self.assertTrue(metrics[0]['alignment_applied'])
        self.assertGreater(metrics[0]['alignment_penalty'], 0.0)
        difference = sum(float((a.detach() - b.detach()).abs().sum()) for a, b in zip(base_model.parameters(), aligned_model.parameters()))
        self.assertGreater(difference, 1e-6)
        self.assertTrue(all(p.grad is None for p in aligned_model.parameters()))

    def test_last_microbatch_schedule_and_weight_compensation(self):
        config = self.config()
        config['training'].update(epochs=2, gradient_accumulation_steps=2)
        with patch('rank_fingerprint.training.gradient_consistency_penalty', wraps=gradient_consistency_penalty) as penalty:
            _, metrics = self.run_training(config, row_count=3)
        self.assertEqual(len(metrics), 4)  # Includes the short final group each epoch.
        self.assertEqual(penalty.call_count, 4)
        for row in metrics:
            expected = row['task_loss'] + row['fingerprint_loss'] + 2 * config['training']['beta_align'] * row['alignment_penalty']
            self.assertAlmostEqual(row['total_loss'], expected, places=5)

    def test_old_projection_config_is_rejected(self):
        config = self.config()
        config['training']['modulation_alpha'] = 0.5
        with self.assertRaisesRegex(ValueError, 'obsolete'):
            validate_method_config(config)

    def test_real_llama_lora_with_nonreentrant_checkpointing(self):
        # Exercise the actual Transformers/PEFT attention and checkpointing path,
        # using random tiny weights rather than downloading a model.
        from transformers import LlamaConfig, LlamaForCausalLM
        from rank_fingerprint.modeling import attach_lora

        config = self.config()
        llama_config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32,
                                   num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
        llama_config._attn_implementation = 'eager'
        llama_config.use_cache = False
        base = LlamaForCausalLM(llama_config)
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        base.enable_input_require_grads()
        # The experiment environment has an unrelated legacy GPTQ installation.
        # Match its runner's isolation of optional quantized dispatchers; this
        # test still uses real dense Llama modules and real PEFT LoRA adapters.
        with patch('peft.import_utils.is_gptqmodel_available', return_value=False), \
             patch('peft.tuners.lora.gptq.is_gptqmodel_available', return_value=False), \
             patch('peft.tuners.lora.awq.is_gptqmodel_available', return_value=False):
            model = attach_lora(base, config)
        frozen = [(parameter, parameter.detach().clone()) for parameter in model.parameters() if not parameter.requires_grad]
        before = {name: parameter.detach().clone() for name, parameter in model.named_parameters() if parameter.requires_grad}
        metrics = train_fingerprint(
            model, TinyTokenizer(),
            [dict(prompt='owner', target_tokens=[4, 5, 6], fingerprint_pair_id='pair_01')],
            [dict(prompt='task', response='ordinary')],
            [dict(prompt='reference', response='context', fingerprint_pair_id='pair_01')],
            config,
        )
        self.assertTrue(metrics[0]['alignment_applied'])
        self.assertTrue(np.isfinite(metrics[0]['alignment_penalty']))
        self.assertTrue(any(not torch.equal(before[name], parameter.detach())
                            for name, parameter in model.named_parameters() if parameter.requires_grad))
        self.assertTrue(all(torch.equal(parameter.detach(), value) for parameter, value in frozen))
