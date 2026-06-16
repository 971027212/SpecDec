"""Step 1：真实 CausalLMRunner 接口的最小测试。"""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from specplatform.core import CandidateNode, CandidateTree
from specplatform.model import (
    CachedTransformersCausalLMRunner,
    CausalLMRunner,
    LinearForwardInput,
    ModelForwardInput,
    ModelForwardOutput,
    Qwen3GraphBackendUnavailable,
    Qwen3GraphCausalLMRunner,
    TorchKVCache,
    TreeForwardInput,
    TreeForwardNode,
    TransformersCausalLMRunner,
    load_causal_lm_runner,
    qwen3_graph_fallback_capabilities,
)
from specplatform.model.qwen3_graph import load_qwen3_graph_or_fallback
from specplatform.verification import LinearVerifyRequest, SamplingLinearVerifier
from specplatform.verification.binary_q import decode_linear_request_binary_q, encode_linear_request_binary_q


class ScriptedCausalLMRunner(CausalLMRunner):
    """测试内部使用的脚本化因果语言模型。

    它不是生产模型实现，只用于验证 CausalLMRunner 接口语义：
    给定 prefix，返回预先登记好的下一 token logits。
    """

    runner_id = "scripted"
    max_len = 16

    def __init__(self, next_tokens_by_prefix: dict[tuple[int, ...], int]) -> None:
        self.next_tokens_by_prefix = dict(next_tokens_by_prefix)

    def encode(self, text: str) -> list[int]:
        """把空格分隔的数字文本编码成 token ids。"""
        return [int(part) for part in text.split()] if text.strip() else []

    def decode(self, token_ids: list[int]) -> str:
        """把 token ids 解码成空格分隔文本。"""
        return " ".join(str(token_id) for token_id in token_ids)

    def forward(self, request: ModelForwardInput) -> ModelForwardOutput:
        """保留 ModelRunner 抽象契约；本测试直接覆盖 next_token_logits。"""
        return ModelForwardOutput(logits=[self.next_token_logits(request.input_ids)])

    def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
        """根据完整 prefix 返回一个 one-hot 风格的 logits 列表。"""
        token_id = self.next_tokens_by_prefix[tuple(prefix_ids)]
        logits = [-10.0] * 8
        logits[token_id] = 10.0
        return logits


class CausalLMRunnerInterfaceTest(unittest.TestCase):
    """验证真实模型接口的最小行为，不接真实权重。"""

    def test_encode_decode_round_trip_for_token_ids(self) -> None:
        """接口应能把文本和 token ids 互相转换。"""
        runner = ScriptedCausalLMRunner({})

        token_ids = runner.encode("1 2 3")

        self.assertEqual(token_ids, [1, 2, 3])
        self.assertEqual(runner.decode(token_ids), "1 2 3")

    def test_greedy_next_token_uses_next_token_logits(self) -> None:
        """greedy_next_token 应从 next_token_logits 里选择最大 logit。"""
        runner = ScriptedCausalLMRunner({(1, 2): 4})

        token_id = runner.greedy_next_token([1, 2])

        self.assertEqual(token_id, 4)

    def test_greedy_next_token_rejects_empty_prefix(self) -> None:
        """空 prefix 没有可验证的 causal context，应被拒绝。"""
        runner = ScriptedCausalLMRunner({})

        with self.assertRaises(ValueError):
            runner.greedy_next_token([])

    def test_next_token_topk_returns_deterministic_logprob_order(self) -> None:
        """默认 top-k 接口应可供 tree draft 使用，且同分按 token id 稳定。"""
        runner = ScriptedCausalLMRunner({(1,): 4})

        topk = runner.next_token_topk([1], 2)

        self.assertEqual([item.token_id for item in topk], [4, 0])
        self.assertEqual([item.rank for item in topk], [0, 1])
        self.assertGreater(topk[0].logprob, topk[1].logprob)

    def test_default_backend_capabilities_describe_eager_fallback_boundary(self) -> None:
        """普通 runner 默认是 eager/top-k 能力，不声称支持 tree attention/KV/CUDA graph。"""
        runner = ScriptedCausalLMRunner({(1,): 4})

        capabilities = runner.backend_capabilities().to_dict()

        self.assertEqual(capabilities["backend_name"], "eager")
        self.assertTrue(capabilities["supports_topk"])
        self.assertFalse(capabilities["supports_batched_next_token"])
        self.assertFalse(capabilities["supports_tree_attention"])
        self.assertFalse(capabilities["supports_kv_cache"])
        self.assertFalse(capabilities["supports_cuda_graph"])

    def test_loader_forwards_attention_backend_to_cached_runner(self) -> None:
        """target service 可通过 loader 启动 hf_cached single-pass verifier backend。"""
        sentinel = object()

        with patch.object(CachedTransformersCausalLMRunner, "from_pretrained", return_value=sentinel) as loader:
            runner = load_causal_lm_runner(
                "/models/qwen3",
                runner_id="target",
                backend="hf_cached",
                device="cuda",
                torch_dtype="fp16",
                attn_implementation="eager",
            )

        self.assertIs(runner, sentinel)
        loader.assert_called_once_with(
            "/models/qwen3",
            runner_id="target",
            device="cuda",
            torch_dtype="fp16",
            device_map=None,
            attn_implementation="eager",
            trust_remote_code=True,
        )

    def test_qwen3_graph_fallback_forwards_attention_backend_to_cached_runner(self) -> None:
        """qwen3_graph fallback 也应保留 attn_implementation，便于远端复现实验。"""
        fallback_runner = CachedTransformersCausalLMRunner(
            runner_id="target",
            tokenizer=object(),
            model=object(),
            max_len=16,
            device="cpu",
        )

        with (
            patch("specplatform.model.qwen3_graph._graph_unavailable_reason", return_value="not wired"),
            patch.object(CachedTransformersCausalLMRunner, "from_pretrained", return_value=fallback_runner) as loader,
        ):
            runner = load_qwen3_graph_or_fallback(
                "/models/qwen3",
                runner_id="target",
                device="cuda",
                torch_dtype="fp16",
                attn_implementation="eager",
            )

        self.assertEqual(runner.backend_name, "qwen3_graph_fallback_hf_cached")
        self.assertTrue(runner.backend_fallback)
        loader.assert_called_once_with(
            "/models/qwen3",
            runner_id="target",
            device="cuda",
            torch_dtype="fp16",
            device_map=None,
            attn_implementation="eager",
            trust_remote_code=True,
        )

    def test_torch_kv_cache_gather_reorders_and_clears_tail(self) -> None:
        """KV cache gather/reorder 应把 src 位置搬到 dest，并清空尾部。"""
        import torch

        cache = TorchKVCache(
            num_layers=1,
            batch_size=1,
            num_key_value_heads=1,
            max_len=4,
            head_dim=1,
            device="cpu",
            dtype=torch.float32,
        )
        cache.k_cache[0, 0, 0, :, 0] = torch.tensor([10.0, 11.0, 12.0, 13.0])
        cache.v_cache[0, 0, 0, :, 0] = torch.tensor([20.0, 21.0, 22.0, 23.0])

        cache.gather(0, [2, 0], [0, 1])

        self.assertEqual(cache.k_cache[0, 0, 0, :, 0].tolist(), [12.0, 10.0, 0.0, 0.0])
        self.assertEqual(cache.v_cache[0, 0, 0, :, 0].tolist(), [22.0, 20.0, 0.0, 0.0])

    def test_qwen3_graph_fallback_capabilities_are_explicit(self) -> None:
        """请求 graph 但 fallback 时，capabilities 必须诚实标记不能当 graph 性能。"""
        capabilities = qwen3_graph_fallback_capabilities("not wired").to_dict()

        self.assertEqual(capabilities["backend_name"], "qwen3_graph_fallback_hf_cached")
        self.assertTrue(capabilities["backend_fallback"])
        self.assertEqual(capabilities["fallback_reason"], "not wired")
        self.assertTrue(capabilities["supports_topk"])
        self.assertTrue(capabilities["supports_batched_next_token"])
        self.assertTrue(capabilities["supports_tree_attention"])
        self.assertTrue(capabilities["supports_kv_cache"])
        self.assertFalse(capabilities["supports_cuda_graph"])

    def test_qwen3_graph_without_fallback_rejects_non_qwen_path(self) -> None:
        """disable fallback 时，不支持的 graph backend 必须 fail fast。"""
        with self.assertRaises(Qwen3GraphBackendUnavailable):
            load_qwen3_graph_or_fallback(
                "/tmp/not-a-qwen-model",
                runner_id="draft",
                device="cpu",
                torch_dtype="fp32",
                allow_fallback=False,
            )

    def test_qwen3_graph_linear_verify_uses_tree_attention_batch_graph(self) -> None:
        """graph linear verifier 应把 linear draft 映射到 chain-tree batch graph。"""
        import torch

        class FakeLinearEngine:
            def reset(self) -> None:
                return None

        class FakeBatchGraphEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls: list[dict[str, object]] = []
                self.forward_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                tokens = [int(value) for value in input_ids[0].tolist()]
                self.prefill_calls.append(
                    {
                        "input_ids": tuple(tokens),
                        "position_ids": tuple(int(value) for value in position_ids[0].tolist()),
                        "batch_idx": int(batch_idx),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "attention_mask_shape": tuple(int(value) for value in attention_mask.shape),
                    }
                )
                logits = torch.full((1, len(tokens), 16), -10.0, dtype=torch.float32)
                logits[0, -1, (tokens[-1] + 1) % 16] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                self.forward_calls.append(
                    {
                        "input_ids": tuple(tuple(int(value) for value in row.tolist()) for row in input_ids),
                        "position_ids": tuple(tuple(int(value) for value in row.tolist()) for row in position_ids),
                        "cache_batch_indices": tuple(int(value) for value in cache_batch_indices.tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "attention_mask_shape": tuple(int(value) for value in attention_mask.shape),
                    }
                )
                logits = torch.full((2, 4, 16), -10.0, dtype=torch.float32)
                for row_index, row in enumerate(input_ids):
                    for node_index, token_id in enumerate(row.tolist()):
                        logits[row_index, node_index, (int(token_id) + 1) % 16] = 10.0
                return logits

        batch_engine = FakeBatchGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(
                encode=lambda text, add_special_tokens=False: [int(part) for part in text.split()],
                decode=lambda token_ids, skip_special_tokens=False: " ".join(str(token_id) for token_id in token_ids),
            ),
            model=SimpleNamespace(dtype=torch.float32),
            engine=FakeLinearEngine(),
            batch_engine=batch_engine,
            max_len=8,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        outputs = runner.linear_verify_batch(
            [
                LinearForwardInput(prefix_ids=[1, 2, 3], draft_tokens=[4], allow_bonus=True),
                LinearForwardInput(prefix_ids=[4, 5], draft_tokens=[6], allow_bonus=True),
            ]
        )

        self.assertEqual(batch_engine.reset_calls, 1)
        self.assertEqual(len(batch_engine.prefill_calls), 2)
        self.assertEqual(len(batch_engine.forward_calls), 1)
        self.assertEqual(batch_engine.forward_calls[0]["input_ids"][0], (4,))
        self.assertEqual(batch_engine.forward_calls[0]["input_ids"][1], (6,))
        self.assertEqual(batch_engine.forward_calls[0]["position_ids"][0][:1], (3,))
        self.assertEqual(batch_engine.forward_calls[0]["position_ids"][1][:1], (2,))
        self.assertEqual(outputs[0].draft_target_tokens, [4])
        self.assertEqual(outputs[0].bonus_token, 5)
        self.assertEqual(outputs[1].draft_target_tokens, [6])
        self.assertEqual(outputs[1].bonus_token, 7)
        self.assertEqual(outputs[0].metadata["linear_forward_batch_kind"], "linear_tree_attention_batch_qwen3_graph")
        self.assertNotEqual(outputs[0].metadata["linear_forward_batch_kind"], "linear_prefix_step_qwen3_graph")
        self.assertTrue(outputs[0].metadata["single_pass_linear_verify"])
        self.assertTrue(outputs[0].metadata["causal_safe_prefix_batch"])
        self.assertTrue(outputs[0].metadata["explicit_kv_cache"])
        self.assertTrue(outputs[0].metadata["cuda_graph"])
        self.assertEqual(outputs[0].metadata["target_forward_call_count"], 1)
        self.assertEqual(outputs[0].metadata["shared_forward_id"], outputs[1].metadata["shared_forward_id"])

    def test_qwen3_graph_linear_verify_groups_mixed_draft_lengths(self) -> None:
        """mixed-length linear batches are split before graph verification."""
        import torch

        class FakeLinearEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = 0
                self.forward_calls = 0
                self.forward_rows_calls = 0
                self.forward_row_indices: list[list[int]] = []
                self.forward_rows_calls = 0
                self.forward_row_indices: list[list[int]] = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 64), -10.0, dtype=torch.float32)
                for index, token_id in enumerate(tokens):
                    logits[0, index, (token_id + 1) % 64] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 64), -10.0, dtype=torch.float32)
                for index, token_id in enumerate(tokens):
                    logits[0, index, (int(token_id) + 1) % 64] = 10.0
                return logits

        class FakeBatchGraphEngine:
            _use_cuda_graphs = False

            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = []
                self.forward_calls = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, cache_seq_indices, attention_mask
                tokens = [int(value) for value in input_ids[0].tolist()]
                self.prefill_calls.append({"batch_idx": int(batch_idx), "tokens": tuple(tokens)})
                logits = torch.full((1, len(tokens), 64), -10.0, dtype=torch.float32)
                logits[0, -1, (tokens[-1] + 1) % 64] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls.append(tuple(tuple(int(value) for value in row.tolist()) for row in input_ids))
                logits = torch.full((*input_ids.shape, 64), -10.0, dtype=torch.float32)
                for row_index, row in enumerate(input_ids):
                    for node_index, token_id in enumerate(row.tolist()):
                        logits[row_index, node_index, (int(token_id) + 1) % 64] = 10.0
                return logits

        engine = FakeLinearEngine()
        batch_engine = FakeBatchGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            batch_engine=batch_engine,
            max_len=16,
            max_graph_tokens=4,
            max_graph_batch_size=3,
            device="cpu",
        )

        outputs = runner.linear_verify_batch(
            [
                LinearForwardInput(prefix_ids=[1, 2], draft_tokens=[3], allow_bonus=True),
                LinearForwardInput(prefix_ids=[10, 11], draft_tokens=[12, 13], allow_bonus=True),
                LinearForwardInput(prefix_ids=[5, 6], draft_tokens=[7], allow_bonus=True),
            ]
        )

        self.assertEqual(batch_engine.reset_calls, 1)
        self.assertEqual(len(batch_engine.prefill_calls), 2)
        self.assertEqual(len(batch_engine.forward_calls), 1)
        self.assertEqual(batch_engine.forward_calls[0], ((3,), (7,)))
        self.assertEqual(engine.reset_calls, 1)
        self.assertEqual(engine.prefill_calls, 1)
        self.assertEqual(engine.forward_calls, 0)
        self.assertEqual(outputs[0].draft_target_tokens, [3])
        self.assertEqual(outputs[0].bonus_token, 4)
        self.assertEqual(outputs[1].draft_target_tokens, [12, 13])
        self.assertEqual(outputs[1].bonus_token, 14)
        self.assertEqual(outputs[2].draft_target_tokens, [7])
        self.assertEqual(outputs[2].bonus_token, 8)
        self.assertEqual(outputs[0].metadata["batch_index"], 0)
        self.assertEqual(outputs[1].metadata["batch_index"], 1)
        self.assertEqual(outputs[2].metadata["batch_index"], 2)
        self.assertTrue(outputs[0].metadata["linear_forward_batch_grouped_by_draft_length"])
        self.assertEqual(outputs[0].metadata["linear_forward_batch_group_count"], 2)
        self.assertEqual(outputs[0].metadata["linear_forward_batch_group_size"], 2)
        self.assertEqual(outputs[1].metadata["linear_forward_batch_group_size"], 1)

    def test_qwen3_graph_linear_verify_explicit_prefix_batch_graph(self) -> None:
        """Explicit prefix backend remains available for backend probes."""
        import torch

        class FakeLinearEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.forward_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 64), -10.0, dtype=torch.float32)
                logits[0, -1, (tokens[-1] + 1) % 64] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 64), -10.0, dtype=torch.float32)
                for index, token_id in enumerate(tokens):
                    logits[0, index, (int(token_id) + 1) % 64] = 10.0
                return logits

        class FakeBatchGraphEngine:
            _use_cuda_graphs = False

            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = 0
                self.forward_calls = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 64), -10.0, dtype=torch.float32)
                if int(batch_idx) == 0:
                    logits[0, -1, 3] = 10.0
                elif int(batch_idx) == 1:
                    logits[0, -1, 12] = 10.0
                else:
                    raise AssertionError(f"unexpected batch row {batch_idx}")
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices
                self.forward_calls.append(
                    {
                        "input_ids": tuple(tuple(int(value) for value in row.tolist()) for row in input_ids),
                        "attention_mask": attention_mask.detach().cpu(),
                    }
                )
                logits = torch.full((*input_ids.shape, 64), -10.0, dtype=torch.float32)
                for row_index, row in enumerate(input_ids):
                    for token_index, token_id in enumerate(row.tolist()):
                        logits[row_index, token_index, (int(token_id) + 1) % 64] = 10.0
                return logits

        engine = FakeLinearEngine()
        batch_engine = FakeBatchGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            batch_engine=batch_engine,
            max_len=16,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        outputs = runner.linear_verify_batch(
            [
                LinearForwardInput(
                    prefix_ids=[1, 2],
                    draft_tokens=[3, 4],
                    allow_bonus=True,
                    metadata={"linear_verify_backend": "prefix"},
                ),
                LinearForwardInput(
                    prefix_ids=[10, 11],
                    draft_tokens=[12, 13],
                    allow_bonus=True,
                    metadata={"linear_verify_backend": "prefix"},
                ),
            ]
        )

        self.assertEqual(engine.reset_calls, 0)
        self.assertEqual(engine.forward_calls, 0)
        self.assertEqual(batch_engine.reset_calls, 1)
        self.assertEqual(batch_engine.prefill_calls, 2)
        self.assertEqual(len(batch_engine.forward_calls), 2)
        self.assertEqual(batch_engine.forward_calls[0]["input_ids"], ((3,), (12,)))
        self.assertEqual(batch_engine.forward_calls[1]["input_ids"], ((4,), (13,)))
        mask = batch_engine.forward_calls[0]["attention_mask"]
        self.assertEqual(mask[0, 0, 0, :4].tolist(), [1.0, 1.0, 1.0, 0.0])
        self.assertEqual(mask[1, 0, 0, :4].tolist(), [1.0, 1.0, 1.0, 0.0])
        self.assertEqual(outputs[0].draft_target_tokens, [3, 4])
        self.assertEqual(outputs[0].bonus_token, 5)
        self.assertEqual(outputs[1].draft_target_tokens, [12, 13])
        self.assertEqual(outputs[1].bonus_token, 14)
        self.assertEqual(outputs[0].metadata["linear_forward_batch_kind"], "linear_prefix_batch_qwen3_graph")
        self.assertFalse(outputs[0].metadata["single_pass_linear_verify"])
        self.assertTrue(outputs[0].metadata["step_batched_linear_verify"])
        self.assertEqual(outputs[0].metadata["graph_decode_step_count"], 2)
        self.assertEqual(outputs[0].metadata["shared_forward_id"], outputs[1].metadata["shared_forward_id"])

    def test_qwen3_graph_linear_verify_single_request_uses_single_pass_graph(self) -> None:
        """batch=1 的 linear verify 不需要绕到 batch tree attention 包装。"""
        import torch

        class FakeLinearEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = 0
                self.forward_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 16), -10.0, dtype=torch.float32)
                for index, token_id in enumerate(tokens):
                    logits[0, index, (token_id + 1) % 16] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 16), -10.0, dtype=torch.float32)
                for index, token_id in enumerate(tokens):
                    logits[0, index, (token_id + 1) % 16] = 10.0
                return logits

        class ForbiddenBatchEngine:
            def reset(self) -> None:
                raise AssertionError("batch tree path should not run for one linear request")

        engine = FakeLinearEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            batch_engine=ForbiddenBatchEngine(),
            max_len=8,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        outputs = runner.linear_verify_batch(
            [LinearForwardInput(prefix_ids=[1, 2, 3], draft_tokens=[4, 5], allow_bonus=True)]
        )

        self.assertEqual(engine.reset_calls, 1)
        self.assertEqual(engine.prefill_calls, 1)
        self.assertEqual(engine.forward_calls, 0)
        self.assertEqual(outputs[0].draft_target_tokens, [4, 5])
        self.assertEqual(outputs[0].bonus_token, 6)
        self.assertEqual(outputs[0].metadata["linear_forward_batch_kind"], "linear_full_prefill_qwen3_graph")
        self.assertTrue(outputs[0].metadata["single_pass_linear_verify"])
        self.assertTrue(outputs[0].metadata["full_prefill_linear_verify"])
        self.assertFalse(outputs[0].metadata["cuda_graph"])

    def test_qwen3_graph_linear_verify_single_request_can_use_batch_path(self) -> None:
        """恢复历史 backend 时，单请求 linear verify 可显式走 batch/prefix path。"""
        import torch

        class ForbiddenSingleEngine:
            def reset(self) -> None:
                raise AssertionError("single-request batch path should not use the single engine")

        class FakeBatchEngine:
            _use_cuda_graphs = False

            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = 0
                self.forward_calls = 0
                self.forward_rows_calls = 0
                self.forward_row_indices: list[list[int]] = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 32), -10.0, dtype=torch.float32)
                logits[0, -1, (tokens[-1] + 1) % 32] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls += 1
                batch_size, token_count = input_ids.shape
                logits = torch.full((batch_size, token_count, 32), -10.0, dtype=torch.float32)
                for row_index in range(batch_size):
                    for token_index in range(token_count):
                        token_id = int(input_ids[row_index, token_index].item())
                        logits[row_index, token_index, (token_id + 1) % 32] = 10.0
                return logits

            def forward_rows(self, *, input_ids, position_ids, row_indices, cache_seq_indices, attention_mask):
                self.forward_rows_calls += 1
                self.forward_row_indices.append([int(row) for row in row_indices.cpu().tolist()])
                return self.forward(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    cache_batch_indices=None,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )

        batch_engine = FakeBatchEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=ForbiddenSingleEngine(),
            batch_engine=batch_engine,
            max_len=16,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        with patch.dict("os.environ", {"SPECPLATFORM_QWEN3_GRAPH_LINEAR_SINGLE_REQUEST_BATCH_PATH": "1"}):
            outputs = runner.linear_verify_batch(
                [LinearForwardInput(prefix_ids=[1, 2, 3], draft_tokens=[4, 5], allow_bonus=True)]
            )

        self.assertEqual(batch_engine.reset_calls, 1)
        self.assertEqual(batch_engine.prefill_calls, 1)
        self.assertGreater(batch_engine.forward_calls, 0)
        self.assertGreater(batch_engine.forward_rows_calls, 0)
        self.assertEqual(batch_engine.forward_row_indices, [[0], [0]])
        self.assertEqual(outputs[0].draft_target_tokens, [4, 5])
        self.assertEqual(outputs[0].bonus_token, 6)
        self.assertEqual(outputs[0].metadata["linear_forward_batch_kind"], "linear_prefix_batch_qwen3_graph")
        self.assertTrue(outputs[0].metadata["linear_forward_batch_grouped_by_draft_length"])
        self.assertTrue(outputs[0].metadata["linear_prefix_batch_compact_forward"])

    def test_qwen3_graph_linear_verify_can_reuse_target_session_cache(self) -> None:
        """SLED/DIP-SD linear verify should stay on the continuous target decode track."""
        import torch

        class FakeLinearEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = 0
                self.forward_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 16), -10.0, dtype=torch.float32)
                for index, token_id in enumerate(tokens):
                    logits[0, index, (token_id + 1) % 16] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls += 1
                token_id = int(input_ids[0, -1].item())
                logits = torch.full((1, 1, 16), -10.0, dtype=torch.float32)
                logits[0, 0, (token_id + 1) % 16] = 10.0
                return logits

        engine = FakeLinearEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            max_len=16,
            max_graph_tokens=4,
            device="cpu",
        )

        first = runner.linear_verify_batch(
            [
                LinearForwardInput(
                    prefix_ids=[1, 2, 3],
                    draft_tokens=[4],
                    allow_bonus=True,
                    metadata={"request_id": "req-a", "proposal_id": "p0"},
                )
            ]
        )[0]
        second = runner.linear_verify_batch(
            [
                LinearForwardInput(
                    prefix_ids=[1, 2, 3, 4, 5],
                    draft_tokens=[6],
                    allow_bonus=True,
                    metadata={"request_id": "req-a", "proposal_id": "p1"},
                )
            ]
        )[0]

        self.assertEqual(engine.reset_calls, 1)
        self.assertEqual(engine.prefill_calls, 1)
        self.assertEqual(first.draft_target_tokens, [4])
        self.assertEqual(first.bonus_token, 5)
        self.assertEqual(second.draft_target_tokens, [6])
        self.assertEqual(second.bonus_token, 7)
        self.assertTrue(second.metadata["target_session_cache_reused"])
        self.assertEqual(second.metadata["linear_forward_batch_kind"], "linear_target_session_qwen3_graph")

    def test_qwen3_graph_sampling_verify_reuses_target_session_after_bonus_commit(self) -> None:
        """Classic sampling verify should commit accepted draft plus sampled bonus."""
        import torch

        class FakeLinearEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = 0
                self.forward_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 16), -10.0, dtype=torch.float32)
                for index, token_id in enumerate(tokens):
                    logits[0, index, (token_id + 1) % 16] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls += 1
                token_id = int(input_ids[0, -1].item())
                logits = torch.full((1, 1, 16), -10.0, dtype=torch.float32)
                logits[0, 0, (token_id + 1) % 16] = 10.0
                return logits

        def delta(token_id: int) -> list[float]:
            probs = [0.0] * 16
            probs[int(token_id)] = 1.0
            return probs

        engine = FakeLinearEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            max_len=16,
            max_graph_tokens=4,
            device="cpu",
        )
        verifier = SamplingLinearVerifier(model=runner)

        first = verifier.verify_request(
            LinearVerifyRequest(
                request_id="req-a",
                proposal_id="p0",
                prefix_ids=[1, 2, 3],
                draft_tokens=[4],
                allow_bonus=True,
                decoding={"mode": "sampling", "seed": 7},
                metadata={
                    "request_id": "req-a",
                    "proposal_id": "p0",
                    "target_session_run_id": "run-sampling",
                    "draft_token_distributions": [delta(4)],
                    "sampling_target_verify_backend": "target_session",
                },
            )
        )
        second = verifier.verify_request(
            LinearVerifyRequest(
                request_id="req-a",
                proposal_id="p1",
                prefix_ids=[1, 2, 3, 4, 5],
                draft_tokens=[6],
                allow_bonus=True,
                decoding={"mode": "sampling", "seed": 7},
                metadata={
                    "request_id": "req-a",
                    "proposal_id": "p1",
                    "target_session_run_id": "run-sampling",
                    "draft_token_distributions": [delta(6)],
                    "sampling_target_verify_backend": "target_session",
                },
            )
        )

        self.assertEqual(engine.reset_calls, 1)
        self.assertEqual(engine.prefill_calls, 1)
        self.assertEqual(first.accepted_prefix_len, 1)
        self.assertEqual(first.bonus_token, 5)
        self.assertEqual(first.metadata["sampling_target_verify_backend"], "target_session_qwen3_graph")
        self.assertEqual(first.metadata["target_session_cache_commit_kind"], "append_one")
        self.assertEqual(first.metadata["target_session_cache_token_count"], 5)
        self.assertTrue(second.metadata["target_session_cache_reused"])
        self.assertEqual(second.accepted_prefix_len, 1)
        self.assertEqual(second.bonus_token, 7)

    def test_qwen3_graph_sampling_verify_rebuilds_session_after_rejection(self) -> None:
        """Classic sampling rejection must replace speculative draft cache with correction path."""
        import torch

        class FakeLinearEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = 0
                self.forward_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 16), -10.0, dtype=torch.float32)
                for index, token_id in enumerate(tokens):
                    logits[0, index, (token_id + 1) % 16] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls += 1
                token_id = int(input_ids[0, -1].item())
                logits = torch.full((1, 1, 16), -10.0, dtype=torch.float32)
                logits[0, 0, (token_id + 1) % 16] = 10.0
                return logits

        def delta(token_id: int) -> list[float]:
            probs = [0.0] * 16
            probs[int(token_id)] = 1.0
            return probs

        engine = FakeLinearEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            max_len=16,
            max_graph_tokens=4,
            device="cpu",
        )
        verifier = SamplingLinearVerifier(model=runner)

        rejected = verifier.verify_request(
            LinearVerifyRequest(
                request_id="req-r",
                proposal_id="p0",
                prefix_ids=[1, 2, 3],
                draft_tokens=[5],
                allow_bonus=True,
                decoding={"mode": "sampling", "seed": 7},
                metadata={
                    "request_id": "req-r",
                    "proposal_id": "p0",
                    "target_session_run_id": "run-sampling",
                    "draft_token_distributions": [delta(5)],
                    "sampling_target_verify_backend": "target_session",
                },
            )
        )
        after_rebuild = verifier.verify_request(
            LinearVerifyRequest(
                request_id="req-r",
                proposal_id="p1",
                prefix_ids=[1, 2, 3, 4],
                draft_tokens=[5],
                allow_bonus=True,
                decoding={"mode": "sampling", "seed": 7},
                metadata={
                    "request_id": "req-r",
                    "proposal_id": "p1",
                    "target_session_run_id": "run-sampling",
                    "draft_token_distributions": [delta(5)],
                    "sampling_target_verify_backend": "target_session",
                },
            )
        )

        self.assertEqual(rejected.accepted_prefix_len, 0)
        self.assertEqual(rejected.correction_token, 4)
        self.assertEqual(rejected.metadata["target_session_cache_commit_kind"], "rebuild_actual_path")
        self.assertEqual(rejected.metadata["target_session_cache_token_count"], 4)
        self.assertTrue(after_rebuild.metadata["target_session_cache_reused"])
        self.assertEqual(after_rebuild.accepted_prefix_len, 1)
        self.assertEqual(after_rebuild.bonus_token, 6)

    def test_qwen3_graph_sampling_batch_verify_reuses_per_request_rows(self) -> None:
        """Classic sampling batch verify should share target decode groups across requests."""
        import torch

        class ForbiddenSingleEngine:
            def reset(self) -> None:
                raise AssertionError("sampling batch verify should use the batch engine")

        class FakeBatchEngine:
            def __init__(self) -> None:
                self.prefill_calls = 0
                self.forward_rows_calls = 0
                self.forward_row_indices: list[list[int]] = []
                self.removed_rows: list[int] = []

            def reset(self) -> None:
                raise AssertionError("batch session verify should not reset all rows")

            def remove_requests(self, rows) -> None:
                self.removed_rows.extend(int(row) for row in rows.cpu().tolist())

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 32), -10.0, dtype=torch.float32)
                for index, token_id in enumerate(tokens):
                    logits[0, index, (token_id + 1) % 32] = 10.0
                return logits

            def forward_rows(self, *, input_ids, position_ids, row_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_seq_indices, attention_mask
                self.forward_rows_calls += 1
                self.forward_row_indices.append([int(row) for row in row_indices.cpu().tolist()])
                logits = torch.full((input_ids.shape[0], 1, 32), -10.0, dtype=torch.float32)
                for row in range(input_ids.shape[0]):
                    token_id = int(input_ids[row, 0].item())
                    logits[row, 0, (token_id + 1) % 32] = 10.0
                return logits

        def sparse_delta_metadata(token_id: int) -> dict[str, object]:
            return {
                "draft_distribution_format": "sparse_nonzero",
                "draft_distribution_vocab_size": 32,
                "draft_token_distribution_indices": [[int(token_id)]],
                "draft_token_distribution_values": [[1.0]],
            }

        batch_engine = FakeBatchEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=ForbiddenSingleEngine(),
            batch_engine=batch_engine,
            max_len=32,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )
        verifier = SamplingLinearVerifier(model=runner)

        with patch.dict("os.environ", {"SPECPLATFORM_QWEN3_GRAPH_LINEAR_BATCH_SESSION_MAX_GROUP_SIZE": "2"}):
            first = verifier.verify_requests_batch(
                [
                    LinearVerifyRequest(
                        request_id="req-a",
                        proposal_id="p0",
                        prefix_ids=[1, 2, 3],
                        draft_tokens=[4],
                        allow_bonus=True,
                        decoding={"mode": "sampling", "seed": 7, "top_k": 1},
                        metadata={
                            "request_id": "req-a",
                            "proposal_id": "p0",
                            "target_session_run_id": "run-batch-sampling",
                            "sampling_target_verify_backend": "target_session",
                            **sparse_delta_metadata(4),
                        },
                    ),
                    LinearVerifyRequest(
                        request_id="req-b",
                        proposal_id="p1",
                        prefix_ids=[7, 8, 9],
                        draft_tokens=[10],
                        allow_bonus=True,
                        decoding={"mode": "sampling", "seed": 7, "top_k": 1},
                        metadata={
                            "request_id": "req-b",
                            "proposal_id": "p1",
                            "target_session_run_id": "run-batch-sampling",
                            "sampling_target_verify_backend": "target_session",
                            **sparse_delta_metadata(10),
                        },
                    ),
                ],
                batch_id="sampling-batch-0",
            )
            second = verifier.verify_requests_batch(
                [
                    LinearVerifyRequest(
                        request_id="req-a",
                        proposal_id="p2",
                        prefix_ids=[1, 2, 3, 4, 5],
                        draft_tokens=[6],
                        allow_bonus=True,
                        decoding={"mode": "sampling", "seed": 7, "top_k": 1},
                        metadata={
                            "request_id": "req-a",
                            "proposal_id": "p2",
                            "target_session_run_id": "run-batch-sampling",
                            "sampling_target_verify_backend": "target_session",
                            **sparse_delta_metadata(6),
                        },
                    ),
                    LinearVerifyRequest(
                        request_id="req-b",
                        proposal_id="p3",
                        prefix_ids=[7, 8, 9, 10, 11],
                        draft_tokens=[12],
                        allow_bonus=True,
                        decoding={"mode": "sampling", "seed": 7, "top_k": 1},
                        metadata={
                            "request_id": "req-b",
                            "proposal_id": "p3",
                            "target_session_run_id": "run-batch-sampling",
                            "sampling_target_verify_backend": "target_session",
                            **sparse_delta_metadata(12),
                        },
                    ),
                ],
                batch_id="sampling-batch-1",
            )

        self.assertEqual([response.bonus_token for response in first], [5, 11])
        self.assertEqual([response.bonus_token for response in second], [7, 13])
        self.assertTrue(all(response.metadata["sampling_target_tensor_native_verify"] for response in first))
        self.assertTrue(all(response.metadata["sampling_target_tensor_native_verify"] for response in second))
        self.assertTrue(first[0].timing["target_forward_events"][0]["metadata"]["response_metadata_compacted"])
        self.assertNotIn("target_forward_events", first[0].timing["target_forward_events"][0]["metadata"])
        self.assertNotIn("target_forward_events", first[0].metadata)
        self.assertNotIn("sampling_trace", first[0].metadata)
        self.assertTrue(first[0].metadata["sampling_response_metadata_compacted"])
        self.assertTrue(first[0].metadata["sampling_trace_compacted"])
        self.assertEqual(first[0].metadata["sampling_trace_count"], 1)
        self.assertEqual(first[0].metadata["sampling_trace_accepted_count"], 1)
        self.assertIsNone(first[0].metadata["sampling_trace_rejected_at"])
        self.assertIn("sampling_trace", first[0].metadata["sampling_response_metadata_removed_keys"])
        self.assertIn("target_forward_event_count", first[0].metadata)
        self.assertIn("target_forward_event_kinds", first[0].metadata)
        self.assertTrue(all(response.metadata["sampling_target_sparse_q_tensor_cached"] for response in first))
        self.assertTrue(all(response.metadata["sampling_target_sparse_q_tensor_lazy_materialization"] for response in first))
        self.assertEqual(
            [response.metadata["sampling_target_sparse_q_tensor_materialized_steps"] for response in first],
            [[0], [0]],
        )
        self.assertTrue(all(response.metadata["sampling_target_accept_scalar_sync_reduced"] for response in first))
        self.assertTrue(
            all(response.metadata["sampling_target_accept_trace_scalar_probs_compacted"] for response in first)
        )
        self.assertTrue(all(response.metadata["sampling_target_sparse_residual_vectorized"] for response in first))
        self.assertEqual(
            [response.metadata["sampling_target_sparse_q_tensor_source"] for response in first],
            ["sparse_metadata", "sparse_metadata"],
        )
        self.assertTrue(all(response.metadata["sampling_target_sparse_p_tensor_verify"] for response in first))
        self.assertTrue(all(response.metadata["sampling_target_session_batch_verify"] for response in first))
        self.assertEqual(
            [response.metadata["sampling_target_verify_backend"] for response in first],
            ["target_session_batch_qwen3_graph", "target_session_batch_qwen3_graph"],
        )
        self.assertEqual(batch_engine.forward_row_indices[0], [0, 1])
        self.assertTrue(all(response.metadata["target_session_cache_reused"] for response in second))
        self.assertEqual(
            [response.metadata["target_session_cache_row_index"] for response in second],
            [0, 1],
        )

    def test_qwen3_graph_sampling_lazy_verify_stops_after_rejection(self) -> None:
        """A rejected classic_spec draft token should not force later draft decode forwards."""
        import torch

        class ForbiddenSingleEngine:
            def reset(self) -> None:
                raise AssertionError("sampling lazy batch verify should use the batch engine")

        class FakeBatchEngine:
            def __init__(self) -> None:
                self.prefill_calls = 0
                self.forward_rows_calls = 0
                self.forward_row_indices: list[list[int]] = []
                self.commit_tokens: list[int] = []

            def reset(self) -> None:
                raise AssertionError("batch session verify should not reset all rows")

            def remove_requests(self, rows) -> None:
                del rows

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 32), -10.0, dtype=torch.float32)
                logits[0, -1, (tokens[-1] + 1) % 32] = 10.0
                return logits

            def forward_rows(self, *, input_ids, position_ids, row_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_seq_indices, attention_mask
                self.forward_rows_calls += 1
                self.forward_row_indices.append([int(row) for row in row_indices.cpu().tolist()])
                self.commit_tokens.extend(int(value) for value in input_ids[:, 0].cpu().tolist())
                logits = torch.full((input_ids.shape[0], 1, 32), -10.0, dtype=torch.float32)
                for row in range(input_ids.shape[0]):
                    token_id = int(input_ids[row, 0].item())
                    logits[row, 0, (token_id + 1) % 32] = 10.0
                return logits

        batch_engine = FakeBatchEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=ForbiddenSingleEngine(),
            batch_engine=batch_engine,
            max_len=32,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )
        verifier = SamplingLinearVerifier(model=runner)
        binary_body = encode_linear_request_binary_q(
            LinearVerifyRequest(
                request_id="req-r",
                proposal_id="p-reject",
                prefix_ids=[1, 2, 3],
                draft_tokens=[9, 10],
                allow_bonus=True,
                decoding={"mode": "sampling", "seed": 7, "top_k": 1},
                metadata={
                    "draft_distribution_format": "sparse_nonzero",
                    "draft_distribution_vocab_size": 32,
                    "draft_token_distribution_indices": [[9], [10]],
                    "draft_token_distribution_values": [[1.0], [1.0]],
                },
            )
        )
        self.assertIsNotNone(binary_body)
        assert binary_body is not None
        binary_q_metadata = dict(decode_linear_request_binary_q(binary_body).metadata)

        responses = verifier.verify_requests_batch(
            [
                LinearVerifyRequest(
                    request_id="req-r",
                    proposal_id="p-reject",
                    prefix_ids=[1, 2, 3],
                    draft_tokens=[9, 10],
                    allow_bonus=True,
                    decoding={"mode": "sampling", "seed": 7, "top_k": 1},
                    metadata={
                        "request_id": "req-r",
                        "proposal_id": "p-reject",
                        "target_session_run_id": "run-lazy-sampling",
                        "sampling_target_verify_backend": "target_session",
                        **binary_q_metadata,
                    },
                )
            ],
            batch_id="sampling-lazy-reject",
        )

        response = responses[0]
        self.assertEqual(response.accepted_prefix_len, 0)
        self.assertEqual(response.correction_token, 4)
        self.assertTrue(response.metadata["sampling_target_lazy_exact_verify"])
        self.assertTrue(response.timing["target_forward_events"][0]["metadata"]["response_metadata_compacted"])
        self.assertNotIn("target_forward_events", response.timing["target_forward_events"][0]["metadata"])
        self.assertTrue(response.metadata["sampling_target_sparse_q_tensor_cached"])
        self.assertTrue(response.metadata["sampling_target_sparse_q_tensor_lazy_materialization"])
        self.assertEqual(response.metadata["sampling_target_sparse_q_tensor_materialized_steps"], [0])
        self.assertEqual(response.metadata["sampling_target_sparse_q_tensor_materialized_step_count"], 1)
        self.assertTrue(response.metadata["sampling_target_accept_scalar_sync_reduced"])
        self.assertTrue(response.metadata["sampling_target_accept_trace_scalar_probs_compacted"])
        self.assertTrue(response.metadata["sampling_target_sparse_residual_vectorized"])
        self.assertEqual(response.metadata["sampling_target_sparse_q_tensor_source"], "binary_flat")
        self.assertTrue(response.metadata["sampling_target_sparse_p_tensor_verify"])
        self.assertEqual(response.metadata["sampling_target_lazy_skipped_draft_forwards"], 2)
        self.assertEqual(response.metadata["target_session_cache_commit_kind"], "append_one")
        self.assertEqual(batch_engine.forward_rows_calls, 1)
        self.assertEqual(batch_engine.commit_tokens, [4])
        self.assertNotIn("target_forward_events", response.metadata)
        self.assertNotIn("sampling_trace", response.metadata)
        self.assertTrue(response.metadata["sampling_response_metadata_compacted"])
        self.assertTrue(response.metadata["sampling_trace_compacted"])
        self.assertEqual(response.metadata["sampling_trace_count"], 1)
        self.assertEqual(response.metadata["sampling_trace_accepted_count"], 0)
        self.assertEqual(response.metadata["sampling_trace_rejected_at"], 0)
        self.assertIn("sampling_trace", response.metadata["sampling_response_metadata_removed_keys"])
        self.assertNotIn(
            "sampling_target_lazy_batch_session_draft_decode",
            response.metadata["target_forward_event_kinds"],
        )

    def test_qwen3_graph_linear_batch_verify_reuses_per_request_rows(self) -> None:
        """Batched SLED verify should keep one continuous target row per request."""
        import torch

        class ForbiddenSingleEngine:
            def reset(self) -> None:
                raise AssertionError("batched linear session verify should not use the single engine")

        class FakeBatchEngine:
            _use_cuda_graphs = False

            def __init__(self) -> None:
                self.prefill_calls = 0
                self.forward_calls = 0
                self.forward_rows_calls = 0
                self.forward_row_indices: list[list[int]] = []
                self.removed_rows: list[int] = []

            def reset(self) -> None:
                raise AssertionError("batch session verify should not reset all rows between batches")

            def remove_requests(self, rows) -> None:
                self.removed_rows.extend(int(row) for row in rows.cpu().tolist())

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 32), -10.0, dtype=torch.float32)
                for index, token_id in enumerate(tokens):
                    logits[0, index, (token_id + 1) % 32] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls += 1
                batch_size, token_count = input_ids.shape
                logits = torch.full((batch_size, token_count, 32), -10.0, dtype=torch.float32)
                for row_index in range(batch_size):
                    for token_index in range(token_count):
                        token_id = int(input_ids[row_index, token_index].item())
                        logits[row_index, token_index, (token_id + 1) % 32] = 10.0
                return logits

            def forward_rows(self, *, input_ids, position_ids, row_indices, cache_seq_indices, attention_mask):
                self.forward_rows_calls += 1
                self.forward_row_indices.append([int(row) for row in row_indices.cpu().tolist()])
                return self.forward(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    cache_batch_indices=None,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )

        batch_engine = FakeBatchEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=ForbiddenSingleEngine(),
            batch_engine=batch_engine,
            max_len=32,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        first = runner.linear_verify_batch(
            [
                LinearForwardInput(
                    prefix_ids=[1, 2, 3],
                    draft_tokens=[4],
                    allow_bonus=True,
                    metadata={"request_id": "req-a", "proposal_id": "p0"},
                ),
                LinearForwardInput(
                    prefix_ids=[7, 8],
                    draft_tokens=[9],
                    allow_bonus=False,
                    metadata={"request_id": "req-b", "proposal_id": "p1"},
                ),
            ]
        )
        second = runner.linear_verify_batch(
            [
                LinearForwardInput(
                    prefix_ids=[1, 2, 3, 4, 5],
                    draft_tokens=[6],
                    allow_bonus=True,
                    metadata={"request_id": "req-a", "proposal_id": "p2"},
                ),
                LinearForwardInput(
                    prefix_ids=[7, 8, 9],
                    draft_tokens=[10],
                    allow_bonus=False,
                    metadata={"request_id": "req-b", "proposal_id": "p3"},
                ),
            ]
        )
        third = runner.linear_verify_batch(
            [
                LinearForwardInput(
                    prefix_ids=[1, 2, 3, 4, 5, 6, 7],
                    draft_tokens=[8],
                    allow_bonus=False,
                    metadata={"request_id": "req-a", "proposal_id": "p4"},
                ),
            ]
        )

        self.assertEqual(batch_engine.prefill_calls, 2)
        self.assertEqual(first[0].draft_target_tokens, [4])
        self.assertEqual(first[0].bonus_token, 5)
        self.assertEqual(first[1].draft_target_tokens, [9])
        self.assertIsNone(first[1].bonus_token)
        self.assertEqual(second[0].draft_target_tokens, [6])
        self.assertEqual(second[0].bonus_token, 7)
        self.assertEqual(second[1].draft_target_tokens, [10])
        self.assertTrue(second[0].metadata["target_session_cache_reused"])
        self.assertTrue(second[1].metadata["target_session_cache_reused"])
        self.assertEqual(second[0].metadata["linear_forward_batch_kind"], "linear_target_batch_session_qwen3_graph")
        self.assertEqual(second[1].metadata["target_session_cache_row_index"], 1)
        self.assertEqual(third[0].draft_target_tokens, [8])
        self.assertTrue(third[0].metadata["target_session_cache_reused"])
        self.assertEqual(third[0].metadata["linear_forward_batch_kind"], "linear_target_batch_session_qwen3_graph")
        self.assertEqual(batch_engine.forward_calls, batch_engine.forward_rows_calls)
        self.assertIn([0], batch_engine.forward_row_indices)
        self.assertIn([1], batch_engine.forward_row_indices)
        self.assertTrue(all(max(rows) <= 1 for rows in batch_engine.forward_row_indices))

    def test_qwen3_graph_linear_verify_backend_metadata_can_force_prefix_batch(self) -> None:
        """Diagnostic legacy-fast replay can bypass request-id session routing explicitly."""
        import torch

        class ForbiddenSingleEngine:
            def reset(self) -> None:
                raise AssertionError("prefix batch verify should not use the single session engine")

        class FakeBatchEngine:
            _use_cuda_graphs = False

            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = 0
                self.forward_calls = 0
                self.forward_rows_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 64), -10.0, dtype=torch.float32)
                logits[0, -1, (tokens[-1] + 1) % 64] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls += 1
                batch_size, token_count = input_ids.shape
                logits = torch.full((batch_size, token_count, 64), -10.0, dtype=torch.float32)
                for row_index in range(batch_size):
                    for token_index in range(token_count):
                        token_id = int(input_ids[row_index, token_index].item())
                        logits[row_index, token_index, (token_id + 1) % 64] = 10.0
                return logits

            def forward_rows(self, *, input_ids, position_ids, row_indices, cache_seq_indices, attention_mask):
                self.forward_rows_calls += 1
                return self.forward(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    cache_batch_indices=None,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )

        batch_engine = FakeBatchEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=ForbiddenSingleEngine(),
            batch_engine=batch_engine,
            max_len=32,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        outputs = runner.linear_verify_batch(
            [
                LinearForwardInput(
                    prefix_ids=[1, 2, 3],
                    draft_tokens=[4, 5],
                    allow_bonus=True,
                    metadata={
                        "request_id": "req-a",
                        "proposal_id": "p0",
                        "linear_verify_backend": "prefix",
                    },
                ),
                LinearForwardInput(
                    prefix_ids=[7, 8, 9],
                    draft_tokens=[10, 11],
                    allow_bonus=True,
                    metadata={
                        "request_id": "req-b",
                        "proposal_id": "p1",
                        "linear_verify_backend": "prefix",
                    },
                ),
            ]
        )

        self.assertEqual(batch_engine.reset_calls, 1)
        self.assertEqual(batch_engine.prefill_calls, 2)
        self.assertGreater(batch_engine.forward_calls, 0)
        self.assertGreater(batch_engine.forward_rows_calls, 0)
        self.assertEqual({output.metadata["linear_forward_batch_kind"] for output in outputs}, {"linear_prefix_batch_qwen3_graph"})
        self.assertEqual({output.metadata["linear_prefix_batch_compact_forward"] for output in outputs}, {True})

    def test_qwen3_graph_linear_verify_backend_metadata_can_force_full_prefill(self) -> None:
        """Explicit full-prefill keeps block verification even when target session env is enabled."""
        import torch

        class FakeLinearEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = 0
                self.forward_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                logits = torch.full((*input_ids.shape, 64), -10.0, dtype=torch.float32)
                for row_index, row in enumerate(input_ids):
                    for token_index, token_id in enumerate(row.tolist()):
                        logits[row_index, token_index, (int(token_id) + 1) % 64] = 10.0
                return logits

            def forward(self, **kwargs):
                del kwargs
                self.forward_calls += 1
                raise AssertionError("full-prefill linear verify should not use session decode")

        engine = FakeLinearEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            batch_engine=None,
            max_len=16,
            max_graph_tokens=4,
            max_graph_batch_size=1,
            device="cpu",
        )

        with patch.dict(
            os.environ,
            {
                "SPECPLATFORM_QWEN3_GRAPH_LINEAR_SESSION_VERIFY": "1",
                "SPECPLATFORM_QWEN3_GRAPH_LINEAR_BATCH_SESSION_VERIFY": "1",
            },
            clear=False,
        ):
            outputs = runner.linear_verify_batch(
                [
                    LinearForwardInput(
                        prefix_ids=[1, 2],
                        draft_tokens=[3, 4],
                        allow_bonus=True,
                        metadata={
                            "request_id": "req-a",
                            "proposal_id": "p0",
                            "linear_verify_backend": "full_prefill",
                        },
                    )
                ]
            )

        self.assertEqual(engine.reset_calls, 1)
        self.assertEqual(engine.prefill_calls, 1)
        self.assertEqual(engine.forward_calls, 0)
        self.assertEqual(outputs[0].draft_target_tokens, [3, 4])
        self.assertEqual(outputs[0].bonus_token, 5)
        self.assertEqual(outputs[0].metadata["linear_forward_batch_kind"], "linear_full_prefill_qwen3_graph")
        self.assertTrue(outputs[0].metadata["full_prefill_linear_verify"])
        self.assertNotIn("linear_session_verify", outputs[0].metadata)

    def test_qwen3_graph_linear_verify_backend_full_prefill_bypasses_batch_tree_path(self) -> None:
        """Full-prefill mode must not silently route multi-request batches to tree attention."""
        import torch

        class FakeLinearEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                logits = torch.full((*input_ids.shape, 128), -10.0, dtype=torch.float32)
                for row_index, row in enumerate(input_ids):
                    for token_index, token_id in enumerate(row.tolist()):
                        logits[row_index, token_index, (int(token_id) + 1) % 128] = 10.0
                return logits

            def forward(self, **kwargs):
                del kwargs
                raise AssertionError("full-prefill batch verify should not use session decode")

        class ForbiddenBatchEngine:
            _use_cuda_graphs = False

            def reset(self) -> None:
                raise AssertionError("full-prefill batch verify should not use batch tree attention")

            def prefill(self, **kwargs):
                del kwargs
                raise AssertionError("full-prefill batch verify should not use batch prefill")

            def forward(self, **kwargs):
                del kwargs
                raise AssertionError("full-prefill batch verify should not use batch forward")

            def forward_rows(self, **kwargs):
                del kwargs
                raise AssertionError("full-prefill batch verify should not use batch forward_rows")

        engine = FakeLinearEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            batch_engine=ForbiddenBatchEngine(),
            max_len=16,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        with patch.dict(
            os.environ,
            {
                "SPECPLATFORM_QWEN3_GRAPH_LINEAR_SESSION_VERIFY": "1",
                "SPECPLATFORM_QWEN3_GRAPH_LINEAR_BATCH_SESSION_VERIFY": "1",
            },
            clear=False,
        ):
            outputs = runner.linear_verify_batch(
                [
                    LinearForwardInput(
                        prefix_ids=[1, 2],
                        draft_tokens=[3],
                        allow_bonus=True,
                        metadata={"request_id": "req-a", "linear_verify_backend": "full_prefill"},
                    ),
                    LinearForwardInput(
                        prefix_ids=[7, 8],
                        draft_tokens=[9],
                        allow_bonus=True,
                        metadata={"request_id": "req-b", "linear_verify_backend": "full_prefill"},
                    ),
                ]
            )

        self.assertEqual(engine.prefill_calls, 2)
        self.assertEqual(engine.reset_calls, 2)
        self.assertEqual([output.metadata["linear_forward_batch_kind"] for output in outputs], [
            "linear_full_prefill_qwen3_graph",
            "linear_full_prefill_qwen3_graph",
        ])
        self.assertEqual(outputs[0].draft_target_tokens, [3])
        self.assertEqual(outputs[0].bonus_token, 4)
        self.assertEqual(outputs[1].draft_target_tokens, [9])
        self.assertEqual(outputs[1].bonus_token, 10)

    def test_qwen3_graph_linear_verify_backend_session_block_keeps_single_request_fast_path(self) -> None:
        """Session-block mode should use the target-session block verifier for one request."""
        import torch

        class FakeLinearEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = 0
                self.forward_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                logits = torch.full((*input_ids.shape, 128), -10.0, dtype=torch.float32)
                for row_index, row in enumerate(input_ids):
                    for token_index, token_id in enumerate(row.tolist()):
                        logits[row_index, token_index, (int(token_id) + 1) % 128] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls += 1
                logits = torch.full((*input_ids.shape, 128), -10.0, dtype=torch.float32)
                for row_index, row in enumerate(input_ids):
                    for token_index, token_id in enumerate(row.tolist()):
                        logits[row_index, token_index, (int(token_id) + 1) % 128] = 10.0
                return logits

        engine = FakeLinearEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            batch_engine=None,
            max_len=16,
            max_graph_tokens=4,
            max_graph_batch_size=1,
            device="cpu",
        )

        outputs = runner.linear_verify_batch(
            [
                LinearForwardInput(
                    prefix_ids=[1, 2],
                    draft_tokens=[3, 4],
                    allow_bonus=True,
                    metadata={"request_id": "req-a", "linear_verify_backend": "session_block"},
                )
            ]
        )

        self.assertEqual(engine.reset_calls, 1)
        self.assertEqual(engine.prefill_calls, 1)
        self.assertEqual(engine.forward_calls, 2)
        self.assertEqual(outputs[0].draft_target_tokens, [3, 4])
        self.assertEqual(outputs[0].bonus_token, 5)
        self.assertEqual(outputs[0].metadata["linear_forward_batch_kind"], "linear_target_session_block_qwen3_graph")
        self.assertTrue(outputs[0].metadata["linear_session_block_verify"])
        self.assertFalse(outputs[0].metadata["full_prefill_linear_verify"])

    def test_qwen3_graph_linear_verify_backend_session_block_batch_falls_back_to_full_prefill(self) -> None:
        """Session-block is a single-request optimization; batches keep block full-prefill verify."""
        import torch

        class FakeLinearEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = 0
                self.forward_calls = 0

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                logits = torch.full((*input_ids.shape, 128), -10.0, dtype=torch.float32)
                for row_index, row in enumerate(input_ids):
                    for token_index, token_id in enumerate(row.tolist()):
                        logits[row_index, token_index, (int(token_id) + 1) % 128] = 10.0
                return logits

            def forward(self, **kwargs):
                del kwargs
                self.forward_calls += 1
                raise AssertionError("multi-request session-block fallback should not use session decode")

        class ForbiddenBatchEngine:
            _use_cuda_graphs = False

            def reset(self) -> None:
                raise AssertionError("multi-request session-block fallback should not use batch tree attention")

            def prefill(self, **kwargs):
                del kwargs
                raise AssertionError("multi-request session-block fallback should not use batch prefill")

            def forward(self, **kwargs):
                del kwargs
                raise AssertionError("multi-request session-block fallback should not use batch forward")

            def forward_rows(self, **kwargs):
                del kwargs
                raise AssertionError("multi-request session-block fallback should not use batch forward_rows")

        engine = FakeLinearEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            batch_engine=ForbiddenBatchEngine(),
            max_len=16,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        outputs = runner.linear_verify_batch(
            [
                LinearForwardInput(
                    prefix_ids=[1, 2],
                    draft_tokens=[3],
                    allow_bonus=True,
                    metadata={"request_id": "req-a", "linear_verify_backend": "session_block"},
                ),
                LinearForwardInput(
                    prefix_ids=[7, 8],
                    draft_tokens=[9],
                    allow_bonus=True,
                    metadata={"request_id": "req-b", "linear_verify_backend": "session_block"},
                ),
            ]
        )

        self.assertEqual(engine.reset_calls, 2)
        self.assertEqual(engine.prefill_calls, 2)
        self.assertEqual(engine.forward_calls, 0)
        self.assertEqual([output.metadata["linear_forward_batch_kind"] for output in outputs], [
            "linear_full_prefill_qwen3_graph",
            "linear_full_prefill_qwen3_graph",
        ])
        self.assertEqual(outputs[0].draft_target_tokens, [3])
        self.assertEqual(outputs[0].bonus_token, 4)
        self.assertEqual(outputs[1].draft_target_tokens, [9])
        self.assertEqual(outputs[1].bonus_token, 10)
        self.assertNotIn("linear_session_block_verify", outputs[0].metadata)

    def test_qwen3_graph_linear_prefix_batch_decode_uses_active_rows(self) -> None:
        """Prefix batch decode should not write padding tokens into inactive cache rows."""
        import torch

        class ForbiddenSingleEngine:
            def reset(self) -> None:
                raise AssertionError("prefix batch verify should not use the single session engine")

        class FakeBatchEngine:
            _use_cuda_graphs = False

            def __init__(self) -> None:
                self.reset_calls = 0
                self.forward_calls = 0
                self.forward_rows_calls = 0
                self.forward_row_indices: list[list[int]] = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 128), -10.0, dtype=torch.float32)
                logits[0, -1, (tokens[-1] + 1) % 128] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls += 1
                batch_size, token_count = input_ids.shape
                logits = torch.full((batch_size, token_count, 128), -10.0, dtype=torch.float32)
                for row_index in range(batch_size):
                    token_id = int(input_ids[row_index, 0].item())
                    logits[row_index, 0, (token_id + 1) % 128] = 10.0
                return logits

            def forward_rows(self, *, input_ids, position_ids, row_indices, cache_seq_indices, attention_mask):
                self.forward_rows_calls += 1
                self.forward_row_indices.append([int(row) for row in row_indices.cpu().tolist()])
                return self.forward(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    cache_batch_indices=None,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )

        batch_engine = FakeBatchEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=ForbiddenSingleEngine(),
            batch_engine=batch_engine,
            max_len=32,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        outputs = runner.linear_verify_batch(
            [
                LinearForwardInput(
                    prefix_ids=[1, 2, 3],
                    draft_tokens=[4, 5],
                    allow_bonus=True,
                    metadata={"linear_verify_backend": "prefix"},
                ),
                LinearForwardInput(
                    prefix_ids=[7, 8, 9],
                    draft_tokens=[10, 99],
                    allow_bonus=True,
                    metadata={"linear_verify_backend": "prefix"},
                ),
            ]
        )

        self.assertEqual(batch_engine.forward_row_indices, [[0, 1], [0]])
        self.assertEqual(outputs[0].draft_target_tokens, [4, 5])
        self.assertEqual(outputs[0].bonus_token, 6)
        self.assertEqual(outputs[1].draft_target_tokens, [10, 11])
        self.assertIsNone(outputs[1].bonus_token)
        self.assertEqual({tuple(output.metadata["linear_prefix_batch_decode_active_sizes"]) for output in outputs}, {(2, 1)})

    def test_qwen3_graph_linear_batch_session_group_size_two_matches_exact_group_size_one(self) -> None:
        """Multi-row session commits must be token-equivalent to the safe one-row exact path."""
        import torch

        class ForbiddenSingleEngine:
            def reset(self) -> None:
                raise AssertionError("batched linear session verify should not use the single engine")

        class FakeBatchEngine:
            _use_cuda_graphs = False

            def __init__(self) -> None:
                self.prefill_calls = 0
                self.forward_calls = 0
                self.forward_rows_calls = 0
                self.forward_row_indices: list[list[int]] = []

            def reset(self) -> None:
                raise AssertionError("batch session verify should not reset all rows between batches")

            def remove_requests(self, rows) -> None:
                del rows

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                tokens = [int(value) for value in input_ids[0].tolist()]
                logits = torch.full((1, len(tokens), 64), -10.0, dtype=torch.float32)
                for index, token_id in enumerate(tokens):
                    logits[0, index, (token_id + 1) % 64] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls += 1
                batch_size, token_count = input_ids.shape
                logits = torch.full((batch_size, token_count, 64), -10.0, dtype=torch.float32)
                for row_index in range(batch_size):
                    for token_index in range(token_count):
                        token_id = int(input_ids[row_index, token_index].item())
                        logits[row_index, token_index, (token_id + 1) % 64] = 10.0
                return logits

            def forward_rows(self, *, input_ids, position_ids, row_indices, cache_seq_indices, attention_mask):
                self.forward_rows_calls += 1
                self.forward_row_indices.append([int(row) for row in row_indices.cpu().tolist()])
                return self.forward(
                    input_ids=input_ids,
                    position_ids=position_ids,
                    cache_batch_indices=None,
                    cache_seq_indices=cache_seq_indices,
                    attention_mask=attention_mask,
                )

        def run(
            max_group_size: int,
            *,
            metadata_group_size: int | None = None,
        ) -> tuple[list[list[tuple[list[int], int | None, bool, int, int, str]]], list[list[int]]]:
            batch_engine = FakeBatchEngine()
            runner = Qwen3GraphCausalLMRunner(
                runner_id="graph",
                tokenizer=SimpleNamespace(pad_token_id=0),
                model=SimpleNamespace(dtype=torch.float32),
                engine=ForbiddenSingleEngine(),
                batch_engine=batch_engine,
                max_len=32,
                max_graph_tokens=4,
                max_graph_batch_size=2,
                device="cpu",
            )
            def metadata(request_id: str, proposal_id: str) -> dict[str, object]:
                result: dict[str, object] = {"request_id": request_id, "proposal_id": proposal_id}
                if metadata_group_size is not None:
                    result["linear_batch_session_max_group_size"] = int(metadata_group_size)
                return result

            with patch.dict(
                "os.environ",
                {"SPECPLATFORM_QWEN3_GRAPH_LINEAR_BATCH_SESSION_MAX_GROUP_SIZE": str(max_group_size)},
            ):
                batches = [
                    runner.linear_verify_batch(
                        [
                            LinearForwardInput(
                                prefix_ids=[1, 2, 3],
                                draft_tokens=[4],
                                allow_bonus=True,
                                metadata=metadata("req-a", "p0"),
                            ),
                            LinearForwardInput(
                                prefix_ids=[7, 8, 9],
                                draft_tokens=[10],
                                allow_bonus=True,
                                metadata=metadata("req-b", "p1"),
                            ),
                        ]
                    ),
                    runner.linear_verify_batch(
                        [
                            LinearForwardInput(
                                prefix_ids=[1, 2, 3, 4, 5],
                                draft_tokens=[6],
                                allow_bonus=True,
                                metadata=metadata("req-a", "p2"),
                            ),
                            LinearForwardInput(
                                prefix_ids=[7, 8, 9, 10, 11],
                                draft_tokens=[12],
                                allow_bonus=True,
                                metadata=metadata("req-b", "p3"),
                            ),
                        ]
                    ),
                ]
            simplified = [
                [
                    (
                        list(output.draft_target_tokens),
                        output.bonus_token,
                        bool(output.metadata["target_session_cache_reused"]),
                        int(output.metadata["target_session_cache_token_count"]),
                        int(output.metadata["linear_batch_session_max_group_size"]),
                        str(output.metadata["linear_batch_session_max_group_size_source"]),
                    )
                    for output in batch
                ]
                for batch in batches
            ]
            return simplified, batch_engine.forward_row_indices

        exact_outputs, exact_row_groups = run(1)
        grouped_outputs, grouped_row_groups = run(2)
        metadata_outputs, metadata_row_groups = run(1, metadata_group_size=2)

        self.assertEqual(
            [[item[:4] for item in batch] for batch in grouped_outputs],
            [[item[:4] for item in batch] for batch in exact_outputs],
        )
        self.assertEqual(
            [[item[:4] for item in batch] for batch in metadata_outputs],
            [[item[:4] for item in batch] for batch in exact_outputs],
        )
        self.assertEqual({item[4:] for batch in exact_outputs for item in batch}, {(1, "env")})
        self.assertEqual({item[4:] for batch in grouped_outputs for item in batch}, {(2, "env")})
        self.assertEqual({item[4:] for batch in metadata_outputs for item in batch}, {(2, "metadata")})
        self.assertTrue(all(len(rows) == 1 for rows in exact_row_groups))
        self.assertIn([0, 1], grouped_row_groups)
        self.assertIn([0, 1], metadata_row_groups)

    def test_qwen3_graph_linear_verify_fails_when_tail_exceeds_captured_shape(self) -> None:
        """strict graph verifier 不应静默退回到 HF cached 或 eager path。"""
        import torch

        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=SimpleNamespace(reset=lambda: None),
            max_len=8,
            max_graph_tokens=2,
            device="cpu",
        )

        with self.assertRaises(Qwen3GraphBackendUnavailable):
            runner.linear_verify_batch(
                [LinearForwardInput(prefix_ids=[1], draft_tokens=[2, 3, 4], allow_bonus=True)]
            )

    def test_qwen3_graph_tree_forward_batch_uses_batch_graph_engine(self) -> None:
        """qwen3_graph tree verify 应走固定 shape BatchGraphEngine，而不是 sequential fallback。"""
        import torch

        class RecordingLock:
            def __init__(self) -> None:
                self.depth = 0
                self.entries = 0

            def __enter__(self):
                self.depth += 1
                self.entries += 1
                return self

            def __exit__(self, exc_type, exc, tb) -> bool:
                self.depth -= 1
                return False

            @property
            def held(self) -> bool:
                return self.depth > 0

        lock = RecordingLock()

        class FakeLinearEngine:
            _lock = lock

            def reset(self) -> None:
                return None

        class FakeBatchGraphEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls: list[dict[str, object]] = []
                self.forward_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                assert lock.held
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                assert lock.held
                tokens = [int(value) for value in input_ids[0].tolist()]
                self.prefill_calls.append(
                    {
                        "batch_idx": int(batch_idx),
                        "input_ids": tuple(tokens),
                        "position_ids": tuple(int(value) for value in position_ids[0].tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "attention_mask_shape": tuple(int(value) for value in attention_mask.shape),
                    }
                )
                logits = torch.full((1, len(tokens), 32), -10.0, dtype=torch.float32)
                logits[0, -1, 7 + int(batch_idx)] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                assert lock.held
                self.forward_calls.append(
                    {
                        "input_ids": tuple(tuple(int(value) for value in row.tolist()) for row in input_ids),
                        "position_ids": tuple(tuple(int(value) for value in row.tolist()) for row in position_ids),
                        "cache_batch_indices": tuple(int(value) for value in cache_batch_indices.tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "attention_mask_shape": tuple(int(value) for value in attention_mask.shape),
                        "row0_node0_allowed": tuple(int(index) for index in torch.where(attention_mask[0, 0, 0] > 0)[0].tolist()),
                        "row0_node1_allowed": tuple(int(index) for index in torch.where(attention_mask[0, 0, 1] > 0)[0].tolist()),
                    }
                )
                logits = torch.full((2, 4, 32), -10.0, dtype=torch.float32)
                logits[0, 0, 8] = 10.0
                logits[0, 1, 9] = 10.0
                logits[1, 0, 10] = 10.0
                return logits

        batch_engine = FakeBatchGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=FakeLinearEngine(),
            batch_engine=batch_engine,
            max_len=8,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        with patch.dict("os.environ", {"SPECPLATFORM_QWEN3_GRAPH_TREE_VERIFY_MODE": "session_single_pass"}):
            outputs = runner.tree_forward_batch(
                [
                    TreeForwardInput(
                        prefix_ids=[1, 2],
                        nodes=[
                            TreeForwardNode(node_id=0, parent_id=None, token_id=7, depth=1),
                            TreeForwardNode(node_id=1, parent_id=0, token_id=8, depth=2),
                        ],
                        metadata={"tree_forward_verify_mode": "batch"},
                    ),
                    TreeForwardInput(
                        prefix_ids=[3, 4, 5],
                        nodes=[TreeForwardNode(node_id=2, parent_id=None, token_id=9, depth=1)],
                        metadata={"tree_forward_verify_mode": "batch"},
                    ),
                ]
            )

        self.assertEqual(batch_engine.reset_calls, 1)
        self.assertEqual(len(batch_engine.prefill_calls), 2)
        self.assertEqual(len(batch_engine.forward_calls), 1)
        self.assertGreater(lock.entries, 0)
        self.assertEqual(batch_engine.forward_calls[0]["input_ids"][0], (7, 8))
        self.assertEqual(batch_engine.forward_calls[0]["position_ids"][0][:2], (2, 3))
        self.assertEqual(batch_engine.forward_calls[0]["cache_seq_indices"][:4], (2, 3, 3, 4))
        self.assertEqual(batch_engine.forward_calls[0]["row0_node0_allowed"], (0, 1, 2))
        self.assertEqual(batch_engine.forward_calls[0]["row0_node1_allowed"], (0, 1, 2, 3))
        self.assertEqual([choice.target_token_id for choice in outputs[0].choices], [7, 8])
        self.assertEqual([choice.parent_node_id for choice in outputs[0].choices], [None, 0])
        self.assertEqual([choice.prefix_len for choice in outputs[0].choices], [2, 3])
        self.assertEqual([choice.target_token_id for choice in outputs[1].choices], [8])
        self.assertEqual(outputs[0].metadata["tree_forward_batch_kind"], "tree_attention_batch_qwen3_graph")
        self.assertTrue(outputs[0].metadata["single_pass_tree_verify"])
        self.assertTrue(outputs[0].metadata["explicit_kv_cache"])
        self.assertTrue(outputs[0].metadata["cuda_graph"])

    def test_qwen3_graph_tree_full_prefill_batches_requests(self) -> None:
        """Full-prefill tree verify should batch rows instead of looping over prefill calls."""
        import torch

        class FakeLinearEngine:
            def reset(self) -> None:
                return None

        class FakeBatchGraphEngine:
            _use_cuda_graphs = False

            def __init__(self) -> None:
                self.prefill_calls = 0

            def reset(self) -> None:
                return None

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls += 1
                raise AssertionError("full-prefill batch path should not call per-request prefill")

        class FakeModel:
            dtype = torch.float32
            config = SimpleNamespace(
                num_hidden_layers=1,
                num_key_value_heads=1,
                hidden_size=4,
                num_attention_heads=1,
            )

            def __init__(self) -> None:
                self.forward_calls: list[dict[str, object]] = []

            def forward(
                self,
                *,
                input_ids,
                position_ids,
                cache_batch_indices,
                cache_seq_indices,
                attention_mask,
                past_key_values,
            ):
                del past_key_values
                self.forward_calls.append(
                    {
                        "input_ids": tuple(tuple(int(value) for value in row.tolist()) for row in input_ids),
                        "position_ids": tuple(tuple(int(value) for value in row.tolist()) for row in position_ids),
                        "cache_batch_indices": tuple(int(value) for value in cache_batch_indices.tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "row0_prefix1_allowed": tuple(
                            int(index) for index in torch.where(torch.isfinite(attention_mask[0, 0, 1]))[0].tolist()
                        ),
                        "row0_node0_allowed": tuple(
                            int(index) for index in torch.where(torch.isfinite(attention_mask[0, 0, 2]))[0].tolist()
                        ),
                        "row0_node1_allowed": tuple(
                            int(index) for index in torch.where(torch.isfinite(attention_mask[0, 0, 3]))[0].tolist()
                        ),
                    }
                )
                logits = torch.full((*input_ids.shape, 32), -10.0, dtype=torch.float32)
                logits[0, 1, 11] = 10.0
                logits[0, 2, 12] = 10.0
                logits[1, 2, 13] = 10.0
                return logits, None

        batch_engine = FakeBatchGraphEngine()
        model = FakeModel()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
            model=model,
            engine=FakeLinearEngine(),
            batch_engine=batch_engine,
            max_len=8,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        with patch.dict(
            "os.environ",
            {
                "SPECPLATFORM_QWEN3_GRAPH_TREE_VERIFY_MODE": "full_prefill",
                "SPECPLATFORM_QWEN3_GRAPH_TREE_FULL_PREFILL_BATCH": "1",
            },
        ):
            outputs = runner.tree_forward_batch(
                [
                    TreeForwardInput(
                        prefix_ids=[1, 2],
                        nodes=[
                            TreeForwardNode(node_id=0, parent_id=None, token_id=7, depth=1),
                            TreeForwardNode(node_id=1, parent_id=0, token_id=8, depth=2),
                        ],
                    ),
                    TreeForwardInput(
                        prefix_ids=[3, 4, 5],
                        nodes=[TreeForwardNode(node_id=2, parent_id=None, token_id=9, depth=1)],
                    ),
                ]
            )

        self.assertEqual(batch_engine.prefill_calls, 0)
        self.assertEqual(len(model.forward_calls), 1)
        call = model.forward_calls[0]
        self.assertEqual(call["input_ids"], ((1, 2, 7, 8), (3, 4, 5, 9)))
        self.assertEqual(call["position_ids"], ((0, 1, 2, 3), (0, 1, 2, 3)))
        self.assertEqual(call["cache_batch_indices"], (0, 0, 0, 0, 1, 1, 1, 1))
        self.assertEqual(call["cache_seq_indices"], (0, 1, 2, 3, 0, 1, 2, 3))
        self.assertEqual(call["row0_prefix1_allowed"], (0, 1))
        self.assertEqual(call["row0_node0_allowed"], (0, 1, 2))
        self.assertEqual(call["row0_node1_allowed"], (0, 1, 2, 3))
        self.assertEqual([choice.target_token_id for choice in outputs[0].choices], [11, 12])
        self.assertEqual([choice.parent_node_id for choice in outputs[0].choices], [None, 0])
        self.assertEqual([choice.target_token_id for choice in outputs[1].choices], [13])
        self.assertEqual(
            {output.metadata["tree_forward_batch_kind"] for output in outputs},
            {"tree_attention_full_prefill_batch_qwen3_graph"},
        )
        self.assertTrue(outputs[0].metadata["batched_full_prefill_tree_verify"])

    def test_qwen3_graph_tree_forward_pads_to_fixed_graph_batch_size(self) -> None:
        """Verifier graph should keep fixed batch shape while reporting the real request count."""
        import torch

        class FakeLinearEngine:
            def reset(self) -> None:
                return None

        class FakeBatchGraphEngine:
            def __init__(self) -> None:
                self.forward_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                return None

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, cache_seq_indices, attention_mask
                logits = torch.full((1, input_ids.shape[1], 32), -10.0, dtype=torch.float32)
                logits[0, -1, 7 + int(batch_idx)] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, attention_mask
                self.forward_calls.append(
                    {
                        "input_shape": tuple(int(value) for value in input_ids.shape),
                        "cache_batch_indices": tuple(int(value) for value in cache_batch_indices.tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                    }
                )
                logits = torch.full((*input_ids.shape, 32), -10.0, dtype=torch.float32)
                logits[0, 0, 9] = 10.0
                return logits

        batch_engine = FakeBatchGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=FakeLinearEngine(),
            batch_engine=batch_engine,
            max_len=8,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        outputs = runner.tree_forward_batch(
            [
                TreeForwardInput(
                    prefix_ids=[1, 2],
                    nodes=[TreeForwardNode(node_id=0, parent_id=None, token_id=7, depth=1)],
                )
            ]
        )

        self.assertEqual(batch_engine.forward_calls[0]["input_shape"], (2, 1))
        self.assertEqual(batch_engine.forward_calls[0]["cache_batch_indices"], (0, 1))
        self.assertEqual(batch_engine.forward_calls[0]["cache_seq_indices"], (2, 0))
        self.assertEqual(outputs[0].metadata["batch_size"], 1)
        self.assertEqual(outputs[0].metadata["active_batch_size"], 2)
        self.assertEqual(outputs[0].metadata["graph_batch_size"], 2)

    def test_qwen3_graph_tree_forward_uses_real_batch_size_without_cuda_graph(self) -> None:
        """When batch CUDA graph is disabled, avoid doing padded fake-row work."""
        import torch

        class FakeLinearEngine:
            def reset(self) -> None:
                return None

        class FakeBatchGraphEngine:
            _use_cuda_graphs = False

            def __init__(self) -> None:
                self.forward_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                return None

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, cache_seq_indices, attention_mask
                logits = torch.full((1, input_ids.shape[1], 32), -10.0, dtype=torch.float32)
                logits[0, -1, 7 + int(batch_idx)] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, attention_mask
                self.forward_calls.append(
                    {
                        "input_shape": tuple(int(value) for value in input_ids.shape),
                        "cache_batch_indices": tuple(int(value) for value in cache_batch_indices.tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                    }
                )
                logits = torch.full((*input_ids.shape, 32), -10.0, dtype=torch.float32)
                logits[0, 0, 9] = 10.0
                return logits

        batch_engine = FakeBatchGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=FakeLinearEngine(),
            batch_engine=batch_engine,
            max_len=8,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        outputs = runner.tree_forward_batch(
            [
                TreeForwardInput(
                    prefix_ids=[1, 2],
                    nodes=[TreeForwardNode(node_id=0, parent_id=None, token_id=7, depth=1)],
                )
            ]
        )

        self.assertEqual(batch_engine.forward_calls[0]["input_shape"], (1, 1))
        self.assertEqual(batch_engine.forward_calls[0]["cache_batch_indices"], (0,))
        self.assertEqual(batch_engine.forward_calls[0]["cache_seq_indices"], (2,))
        self.assertEqual(outputs[0].metadata["batch_size"], 1)
        self.assertEqual(outputs[0].metadata["active_batch_size"], 1)
        self.assertEqual(outputs[0].metadata["graph_batch_size"], 1)
        self.assertFalse(outputs[0].metadata["cuda_graph"])

    def test_batch_graph_engine_serializes_kv_mutations(self) -> None:
        """BatchGraphEngine methods should lock around KV cache mutations."""
        import torch

        from specplatform.model.qwen3_graph_backend.graph import BatchGraphEngine

        class RecordingLock:
            def __init__(self) -> None:
                self.depth = 0
                self.entries = 0

            def __enter__(self):
                self.depth += 1
                self.entries += 1
                return self

            def __exit__(self, exc_type, exc, tb) -> bool:
                self.depth -= 1
                return False

            @property
            def held(self) -> bool:
                return self.depth > 0

        class FakePrefillContext:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb) -> bool:
                return False

        class FakeCache:
            def __init__(self, lock: RecordingLock) -> None:
                self.lock = lock
                self.events: list[str] = []
                self.seq_indices = torch.arange(6, dtype=torch.long)
                self.active_batch_size = None

            def prefill_context(self, n_beams: int, batch_idx: int):
                self.events.append(f"prefill:{n_beams}:{batch_idx}:{self.lock.held}")
                return FakePrefillContext()

            def gather(self, batch_idx, src_indices, dest_indices) -> None:
                self.events.append(f"gather:{int(batch_idx)}:{self.lock.held}")

            def clear(self, batch_indices=None) -> None:
                suffix = "all" if batch_indices is None else "some"
                self.events.append(f"clear:{suffix}:{self.lock.held}")

        class FakeModel:
            def __init__(self, lock: RecordingLock) -> None:
                self.lock = lock
                self.forward_lock_states: list[bool] = []

            def forward(self, **kwargs):
                self.forward_lock_states.append(self.lock.held)
                input_ids = kwargs["input_ids"]
                return torch.zeros((*input_ids.shape, 8), dtype=torch.float32), None

        lock = RecordingLock()
        fake_model = FakeModel(lock)
        fake_cache = FakeCache(lock)
        engine = BatchGraphEngine.__new__(BatchGraphEngine)
        engine._lock = lock
        engine._use_cuda_graphs = False
        engine._replays = {}
        engine._logger = SimpleNamespace(debug=lambda *_args, **_kwargs: None)
        engine._model = fake_model
        engine._device = "cpu"
        engine._dtype = torch.float32
        engine._past_key_values = fake_cache

        input_ids = torch.ones((2, 3), dtype=torch.long)
        position_ids = torch.zeros((2, 3), dtype=torch.long)
        cache_batch_indices = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
        cache_seq_indices = torch.zeros((6,), dtype=torch.long)
        attention_mask = torch.ones((2, 1, 3, 8), dtype=torch.float32)

        engine.forward(
            input_ids=input_ids,
            position_ids=position_ids,
            cache_batch_indices=cache_batch_indices,
            cache_seq_indices=cache_seq_indices,
            attention_mask=attention_mask,
        )
        engine.prefill(
            input_ids=input_ids[:1],
            position_ids=position_ids[:1],
            batch_idx=1,
            cache_seq_indices=cache_seq_indices[:3],
            attention_mask=attention_mask[:1],
        )
        engine.gather(1, torch.tensor([0]), torch.tensor([1]))
        engine.reset()
        engine.remove_requests(torch.tensor([1]))

        self.assertEqual(fake_model.forward_lock_states, [True, True])
        self.assertEqual(fake_cache.events, ["prefill:3:1:True", "gather:1:True", "clear:all:True", "clear:some:True"])
        self.assertGreaterEqual(lock.entries, 5)

    def test_qwen3_graph_generate_tree_topk_batch_graph_uses_batch_graph_engine(self) -> None:
        """draft-side official batch tree expansion should use one BatchGraphEngine forward step."""
        import torch

        class FakeLinearEngine:
            def reset(self) -> None:
                return None

        class FakeBatchGraphEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls: list[dict[str, object]] = []
                self.forward_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                self.prefill_calls.append(
                    {
                        "batch_idx": int(batch_idx),
                        "input_ids": tuple(int(value) for value in input_ids[0].tolist()),
                        "position_ids": tuple(int(value) for value in position_ids[0].tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "attention_mask_shape": tuple(int(value) for value in attention_mask.shape),
                    }
                )
                logits = torch.full((1, input_ids.shape[1], 32), -10.0, dtype=torch.float32)
                logits[0, -1, 2 + (3 * int(batch_idx))] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                self.forward_calls.append(
                    {
                        "input_ids": tuple(tuple(int(value) for value in row.tolist()) for row in input_ids),
                        "position_ids": tuple(tuple(int(value) for value in row.tolist()) for row in position_ids),
                        "cache_batch_indices": tuple(int(value) for value in cache_batch_indices.tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "attention_mask_shape": tuple(int(value) for value in attention_mask.shape),
                        "row0_allowed": tuple(int(index) for index in torch.where(attention_mask[0, 0, 0] > 0)[0].tolist()),
                        "row1_allowed": tuple(int(index) for index in torch.where(attention_mask[1, 0, 0] > 0)[0].tolist()),
                    }
                )
                logits = torch.full((2, 4, 32), -10.0, dtype=torch.float32)
                logits[0, 0, 4] = 10.0
                logits[1, 0, 8] = 10.0
                return logits

        batch_engine = FakeBatchGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=FakeLinearEngine(),
            batch_engine=batch_engine,
            max_len=8,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )

        results = runner.generate_tree_topk_batch_graph(
            [
                {
                    "prefix_ids": [1, 11],
                    "max_depth": 2,
                    "max_branches": 1,
                    "max_nodes": 4,
                    "draft_batch_index": 1,
                    "request_id": "r0",
                    "runner_id": "draft0",
                    "metadata": {},
                },
                {
                    "prefix_ids": [3, 13],
                    "max_depth": 2,
                    "max_branches": 1,
                    "max_nodes": 4,
                    "draft_batch_index": 0,
                    "request_id": "r1",
                    "runner_id": "draft1",
                    "metadata": {},
                },
            ]
        )

        self.assertEqual(batch_engine.reset_calls, 1)
        self.assertEqual(len(batch_engine.prefill_calls), 2)
        self.assertEqual([call["batch_idx"] for call in batch_engine.prefill_calls], [1, 0])
        self.assertEqual(len(batch_engine.forward_calls), 1)
        self.assertEqual(batch_engine.forward_calls[0]["input_ids"][0], (2, 0, 0, 0))
        self.assertEqual(batch_engine.forward_calls[0]["input_ids"][1], (5, 0, 0, 0))
        self.assertEqual(batch_engine.forward_calls[0]["cache_seq_indices"][:4], (2, 7, 7, 7))
        self.assertEqual(batch_engine.forward_calls[0]["row0_allowed"], (0, 1, 2))
        self.assertEqual(batch_engine.forward_calls[0]["row1_allowed"], (0, 1, 2))
        self.assertEqual([node.token_id for node in results[0]["tree"].nodes], [5, 8])
        self.assertEqual([node.parent_id for node in results[0]["tree"].nodes], [None, 0])
        self.assertEqual([node.token_id for node in results[1]["tree"].nodes], [2, 4])
        self.assertTrue(results[0]["metadata"]["official_batch_tree_draft"])
        self.assertEqual(results[0]["metadata"]["tree_draft_backend"], "qwen3_batch_graph_official")
        self.assertEqual(results[0]["metadata"]["official_draft_batch_index"], 1)
        self.assertEqual(results[1]["metadata"]["official_draft_batch_index"], 0)

    def test_qwen3_graph_batch_tree_budget_trim_gathers_kv(self) -> None:
        """official batch tree trim must compact draft KV positions with BatchGraphEngine.gather."""
        import torch

        class FakeLinearEngine:
            def reset(self) -> None:
                return None

        class FakeBatchGraphEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.gather_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                logits = torch.full((1, input_ids.shape[1], 32), -10.0, dtype=torch.float32)
                logits[0, -1, 2] = 10.0
                logits[0, -1, 3] = 9.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_input_ids = tuple(int(value) for value in input_ids[0].tolist())
                logits = torch.full((1, 4, 32), -10.0, dtype=torch.float32)
                logits[0, 0, 4] = 10.0
                logits[0, 1, 6] = 0.0
                return logits

            def gather(self, batch_idx, src_indices, dest_indices):
                self.gather_calls.append(
                    {
                        "batch_idx": int(batch_idx),
                        "src_indices": tuple(int(value) for value in src_indices.cpu().tolist()),
                        "dest_indices": tuple(int(value) for value in dest_indices.cpu().tolist()),
                    }
                )

        batch_engine = FakeBatchGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=FakeLinearEngine(),
            batch_engine=batch_engine,
            max_len=8,
            max_graph_tokens=4,
            max_graph_batch_size=1,
            device="cpu",
        )

        result = runner.generate_tree_topk_batch_graph(
            [
                {
                    "prefix_ids": [1],
                    "max_depth": 2,
                    "max_branches": 2,
                    "max_nodes": 2,
                    "request_id": "req-1",
                    "runner_id": "draft-graph",
                    "metadata": {},
                }
            ]
        )[0]

        self.assertEqual(batch_engine.forward_input_ids, (2, 3, 0, 0))
        self.assertEqual([node.token_id for node in result["tree"].nodes], [2, 4])
        self.assertEqual([node.parent_id for node in result["tree"].nodes], [None, 0])
        self.assertEqual(batch_engine.gather_calls, [{"batch_idx": 0, "src_indices": (1, 3), "dest_indices": (1, 2)}])
        self.assertTrue(result["metadata"]["official_budget_kv_gather"])
        gather_events = [
            event
            for event in result["metadata"]["draft_token_forward_events"]
            if event["phase"] == "draft.batch_graph_budget_gather"
        ]
        self.assertEqual(gather_events[0]["source_seq_indices"], [1, 3])
        self.assertEqual(gather_events[0]["dest_seq_indices"], [1, 2])

    def test_qwen3_graph_official_commit_gathers_batch_engine_kv(self) -> None:
        """acceptance commit should expose official gather to draft BatchGraphEngine."""
        import torch

        class FakeBatchGraphEngine:
            def __init__(self) -> None:
                self.gather_calls = []

            def gather(self, batch_idx, src_indices, dest_indices):
                self.gather_calls.append(
                    {
                        "batch_idx": int(batch_idx),
                        "src_indices": tuple(int(value) for value in src_indices.cpu().tolist()),
                        "dest_indices": tuple(int(value) for value in dest_indices.cpu().tolist()),
                    }
                )

        batch_engine = FakeBatchGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=SimpleNamespace(),
            batch_engine=batch_engine,
            max_len=8,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )
        runner._official_draft_batch_indices["req-1"] = 1

        metadata = runner.official_specedge_commit_acceptance(
            request_id="req-1",
            batch_index=None,
            source_seq_indices=[0, 1, 4],
            dest_seq_indices=[0, 1, 2],
            prefix_ids=[10, 2, 9],
            retained_tree={"nodes": [{"node_id": 0}]},
            reused_proactive_tree=True,
        )

        self.assertEqual(batch_engine.gather_calls, [{"batch_idx": 1, "src_indices": (0, 1, 4), "dest_indices": (0, 1, 2)}])
        self.assertTrue(metadata["official_draft_kv_gather"])
        self.assertEqual(metadata["retained_tree_node_count"], 1)
        self.assertTrue(metadata["reused_proactive_tree"])

    def test_qwen3_graph_greedy_commit_retargets_after_proactive_overshoot(self) -> None:
        """Linear acceptance commit should keep prefix KV and overwrite the target-confirmed tail."""
        import torch

        class FakeGraphEngine:
            def __init__(self) -> None:
                self.forward_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                return None

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del cache_batch_indices
                self.forward_calls.append(
                    {
                        "input_ids": tuple(int(value) for value in input_ids[0].tolist()),
                        "position_ids": tuple(int(value) for value in position_ids[0].tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "allowed": tuple(int(index) for index in torch.where(attention_mask[0, 0, 0] > 0)[0].tolist()),
                    }
                )
                logits = torch.full((1, input_ids.shape[1], 16), -10.0, dtype=torch.float32)
                logits[0, -1, 10] = 10.0
                return logits

        engine = FakeGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            max_len=8,
            max_graph_tokens=4,
            device="cpu",
        )
        runner._greedy_draft_cache = {
            "cache_key": "edge-0:req-1",
            "tokens": (1, 2, 3, 4, 5, 6),
            "next_logits": torch.zeros(16),
            "request_id": "req-1",
            "runner_id": "edge-0",
        }

        metadata = runner.commit_greedy_draft_acceptance(
            request_id="req-1",
            runner_id="edge-0",
            prefix_ids=[1, 2],
            draft_tokens=[3, 4],
            accepted_tokens=[3],
            bonus_token=9,
        )

        self.assertTrue(metadata["greedy_draft_accept_cache_commit"])
        self.assertTrue(metadata["retargeted_greedy_cache"])
        self.assertEqual(metadata["cached_token_count_before"], 6)
        self.assertEqual(metadata["common_prefix_len"], 3)
        self.assertEqual(engine.forward_calls, [{"input_ids": (9,), "position_ids": (3,), "cache_seq_indices": (3,), "allowed": (0, 1, 2, 3)}])
        assert runner._greedy_draft_cache is not None
        self.assertEqual(runner._greedy_draft_cache["tokens"], (1, 2, 3, 9))
        self.assertEqual(int(torch.argmax(runner._greedy_draft_cache["next_logits"]).item()), 10)

    def test_qwen3_graph_grows_official_state_without_reset_or_prefill(self) -> None:
        """persistent official grow should consume gathered KV instead of full-prefix prefill."""
        import torch

        class FakeLinearEngine:
            def reset(self) -> None:
                return None

        class FakeBatchGraphEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = []
                self.forward_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, **kwargs):
                self.prefill_calls.append(kwargs)
                raise AssertionError("official persistent grow must not prefill")

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                call_index = len(self.forward_calls)
                self.forward_calls.append(
                    {
                        "input_ids": tuple(tuple(int(value) for value in row.tolist()) for row in input_ids),
                        "position_ids": tuple(tuple(int(value) for value in row.tolist()) for row in position_ids),
                        "cache_batch_indices": tuple(int(value) for value in cache_batch_indices.tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "row1_allowed": tuple(int(index) for index in torch.where(attention_mask[1, 0, 0] > 0)[0].tolist()),
                    }
                )
                logits = torch.full((2, 4, 32), -10.0, dtype=torch.float32)
                logits[1, 0, 11 + call_index] = 10.0
                return logits

        batch_engine = FakeBatchGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=FakeLinearEngine(),
            batch_engine=batch_engine,
            max_len=8,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )
        runner._official_draft_batch_indices["req-1"] = 1

        result = runner.grow_official_tree_batch_graph(
            [
                {
                    "prefix_ids": [10, 2, 9],
                    "tree": {"root_prefix_len": 3, "nodes": []},
                    "tree_node_statuses": {},
                    "needs_prefix_tail_forward": True,
                    "draft_batch_index": None,
                    "max_depth": 2,
                    "max_branches": 1,
                    "max_nodes": 4,
                    "request_id": "req-1",
                    "runner_id": "draft-graph",
                    "metadata": {},
                }
            ]
        )[0]

        self.assertEqual(batch_engine.reset_calls, 0)
        self.assertEqual(batch_engine.prefill_calls, [])
        self.assertEqual(len(batch_engine.forward_calls), 2)
        self.assertEqual(batch_engine.forward_calls[0]["input_ids"][1], (9, 0, 0, 0))
        self.assertEqual(batch_engine.forward_calls[0]["position_ids"][1][0], 2)
        self.assertEqual(batch_engine.forward_calls[0]["cache_seq_indices"][4:8], (2, 7, 7, 7))
        self.assertEqual(batch_engine.forward_calls[0]["row1_allowed"], (0, 1, 2))
        self.assertEqual(batch_engine.forward_calls[1]["input_ids"][1], (11, 0, 0, 0))
        self.assertEqual(batch_engine.forward_calls[1]["position_ids"][1][0], 3)
        self.assertEqual(batch_engine.forward_calls[1]["cache_seq_indices"][4:8], (3, 7, 7, 7))
        self.assertEqual(batch_engine.forward_calls[1]["row1_allowed"], (0, 1, 2, 3))
        self.assertEqual([node.token_id for node in result["tree"].nodes], [11, 12])
        self.assertEqual([node.parent_id for node in result["tree"].nodes], [None, 0])
        self.assertTrue(result["metadata"]["official_persistent_kv_reused"])
        self.assertFalse(result["metadata"]["official_needs_prefix_tail_forward"])
        self.assertEqual(result["metadata"]["tree_draft_backend"], "qwen3_batch_graph_official_grow")
        self.assertEqual(result["metadata"]["tree_node_statuses"], {"0": 10, "1": 15})

    def test_qwen3_graph_official_state_grow_budget_trim_gathers_kv(self) -> None:
        """persistent official grow trim must keep CandidateTree indices aligned with draft KV."""
        import torch

        class FakeLinearEngine:
            def reset(self) -> None:
                return None

        class FakeBatchGraphEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = []
                self.forward_calls: list[dict[str, object]] = []
                self.gather_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, **kwargs):
                self.prefill_calls.append(kwargs)
                raise AssertionError("official persistent grow trim must not prefill")

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls.append(
                    {"input_ids": tuple(tuple(int(value) for value in row.tolist()) for row in input_ids)}
                )
                logits = torch.full((2, 4, 32), -10.0, dtype=torch.float32)
                logits[1, 0, 4] = 10.0
                logits[1, 1, 6] = 0.0
                return logits

            def gather(self, batch_idx, src_indices, dest_indices):
                self.gather_calls.append(
                    {
                        "batch_idx": int(batch_idx),
                        "src_indices": tuple(int(value) for value in src_indices.cpu().tolist()),
                        "dest_indices": tuple(int(value) for value in dest_indices.cpu().tolist()),
                    }
                )

        batch_engine = FakeBatchGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=FakeLinearEngine(),
            batch_engine=batch_engine,
            max_len=8,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )
        tree = CandidateTree(
            root_prefix_len=1,
            nodes=[
                CandidateNode(0, None, 2, 1, -0.1, "draft-graph"),
                CandidateNode(1, None, 3, 1, -2.0, "draft-graph"),
            ],
        )

        result = runner.grow_official_tree_batch_graph(
            [
                {
                    "prefix_ids": [10],
                    "tree": tree.to_dict(),
                    "tree_node_statuses": {"0": 15, "1": 15},
                    "needs_prefix_tail_forward": False,
                    "draft_batch_index": 1,
                    "max_depth": 2,
                    "max_branches": 1,
                    "max_nodes": 2,
                    "request_id": "req-1",
                    "runner_id": "draft-graph",
                    "metadata": {},
                }
            ]
        )[0]

        self.assertEqual(batch_engine.reset_calls, 0)
        self.assertEqual(batch_engine.prefill_calls, [])
        self.assertEqual(batch_engine.forward_calls[0]["input_ids"][1], (2, 3, 0, 0))
        self.assertEqual([node.token_id for node in result["tree"].nodes], [2, 4])
        self.assertEqual([node.parent_id for node in result["tree"].nodes], [None, 0])
        self.assertEqual(batch_engine.gather_calls, [{"batch_idx": 1, "src_indices": (1, 3), "dest_indices": (1, 2)}])
        gather_events = [
            event
            for event in result["metadata"]["draft_token_forward_events"]
            if event["phase"] == "draft.batch_graph_official_grow_budget_gather"
        ]
        self.assertEqual(gather_events[0]["source_seq_indices"], [1, 3])
        self.assertEqual(gather_events[0]["dest_seq_indices"], [1, 2])

    def test_qwen3_graph_generates_official_proactive_without_reset_or_prefill(self) -> None:
        """official proactive should select/grow POST nodes on the persistent draft KV row."""
        import torch

        class FakeLinearEngine:
            def reset(self) -> None:
                return None

        class FakeBatchGraphEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls = []
                self.forward_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, **kwargs):
                self.prefill_calls.append(kwargs)
                raise AssertionError("official proactive graph must not prefill")

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                call_index = len(self.forward_calls)
                self.forward_calls.append(
                    {
                        "input_ids": tuple(tuple(int(value) for value in row.tolist()) for row in input_ids),
                        "position_ids": tuple(tuple(int(value) for value in row.tolist()) for row in position_ids),
                        "cache_batch_indices": tuple(int(value) for value in cache_batch_indices.tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "row1_allowed": tuple(int(index) for index in torch.where(attention_mask[1, 0, 0] > 0)[0].tolist()),
                    }
                )
                logits = torch.full((2, 4, 32), -10.0, dtype=torch.float32)
                logits[1, 0, 9 if call_index == 0 else 11] = 10.0
                if call_index == 1:
                    logits[1, 0, 12] = 0.0
                return logits

        batch_engine = FakeBatchGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(pad_token_id=0, eos_token_id=0),
            model=SimpleNamespace(dtype=torch.float32),
            engine=FakeLinearEngine(),
            batch_engine=batch_engine,
            max_len=8,
            max_graph_tokens=4,
            max_graph_batch_size=2,
            device="cpu",
        )
        tree = CandidateTree(
            root_prefix_len=1,
            nodes=[CandidateNode(0, None, 2, 1, -0.1, "draft-graph")],
        )

        result = runner.generate_official_proactive_graph(
            {
                "prefix_ids": [10],
                "tree": tree.to_dict(),
                "tree_node_statuses": {"0": 10},
                "draft_batch_index": 1,
                "max_depth": 1,
                "max_branches": 2,
                "max_nodes": 2,
                "max_leaf_beams": 1,
                "root_top_k": 1,
                "prompt_len": 1,
                "max_new_tokens": 4,
                "request_id": "req-1",
                "runner_id": "draft-graph",
                "metadata": {},
            }
        )

        assert result is not None
        self.assertEqual(batch_engine.reset_calls, 0)
        self.assertEqual(batch_engine.prefill_calls, [])
        self.assertEqual(len(batch_engine.forward_calls), 2)
        self.assertEqual(batch_engine.forward_calls[0]["input_ids"][1], (2, 0, 0, 0))
        self.assertEqual(batch_engine.forward_calls[0]["position_ids"][1][0], 1)
        self.assertEqual(batch_engine.forward_calls[0]["cache_seq_indices"][4:8], (1, 7, 7, 7))
        self.assertEqual(batch_engine.forward_calls[0]["row1_allowed"], (0, 1))
        self.assertEqual(batch_engine.forward_calls[1]["input_ids"][1], (9, 0, 0, 0))
        self.assertEqual(batch_engine.forward_calls[1]["position_ids"][1][0], 2)
        self.assertEqual(batch_engine.forward_calls[1]["cache_seq_indices"][4:8], (2, 7, 7, 7))
        self.assertEqual(batch_engine.forward_calls[1]["row1_allowed"], (0, 1, 2))
        self.assertEqual(result["parent_node_id"], 0)
        self.assertEqual(result["root_token_id"], 9)
        self.assertEqual(result["root_status"], 25)
        self.assertEqual([node.token_id for node in result["subtree"].nodes], [11])
        self.assertEqual(result["subtree_statuses"], {"0": 15})
        self.assertTrue(result["metadata"]["official_proactive_graph"])
        self.assertTrue(result["metadata"]["official_persistent_kv_reused"])
        self.assertTrue(result["metadata"]["official_proactive_budget_pruning"])
        self.assertEqual(result["metadata"]["tree_draft_backend"], "qwen3_batch_graph_official_proactive")

    def test_qwen3_graph_greedy_generation_prefills_once_then_decodes_with_kv(self) -> None:
        """Linear graph greedy drafting should reuse prefix KV instead of re-prefilling per token."""
        import torch

        class FakeGraphEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls: list[dict[str, object]] = []
                self.forward_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                self.prefill_calls.append(
                    {
                        "input_ids": tuple(int(value) for value in input_ids[0].tolist()),
                        "position_ids": tuple(int(value) for value in position_ids[0].tolist()),
                        "batch_idx": int(batch_idx),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "last_row_allowed": tuple(
                            int(index) for index in torch.where(attention_mask[0, 0, -1] > 0)[0].tolist()
                        ),
                    }
                )
                logits = torch.full((1, input_ids.shape[1], 16), -10.0, dtype=torch.float32)
                logits[0, -1, 3] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                self.forward_calls.append(
                    {
                        "input_ids": tuple(int(value) for value in input_ids[0].tolist()),
                        "position_ids": tuple(int(value) for value in position_ids[0].tolist()),
                        "cache_batch_indices": tuple(int(value) for value in cache_batch_indices.tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "row0_allowed": tuple(int(index) for index in torch.where(attention_mask[0, 0, 0] > 0)[0].tolist()),
                    }
                )
                next_token = 3 + len(self.forward_calls)
                logits = torch.full((1, input_ids.shape[1], 16), -10.0, dtype=torch.float32)
                logits[0, -1, next_token] = 10.0
                return logits

        engine = FakeGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            max_len=8,
            max_graph_tokens=4,
            device="cpu",
        )

        result = runner.generate_greedy_tokens_graph(
            prefix_ids=[1, 2],
            max_tokens=3,
            request_id="req",
            runner_id="draft-graph",
        )

        self.assertEqual(result["tokens"], [3, 4, 5])
        self.assertEqual(engine.reset_calls, 1)
        self.assertEqual(len(engine.prefill_calls), 1)
        self.assertEqual(engine.prefill_calls[0]["input_ids"], (1, 2))
        self.assertEqual(engine.prefill_calls[0]["position_ids"], (0, 1))
        self.assertEqual(engine.prefill_calls[0]["cache_seq_indices"], (0, 1))
        self.assertEqual(engine.prefill_calls[0]["last_row_allowed"], (0, 1))
        self.assertEqual(len(engine.forward_calls), 3)
        self.assertEqual(engine.forward_calls[0]["input_ids"], (3,))
        self.assertEqual(engine.forward_calls[0]["position_ids"], (2,))
        self.assertEqual(engine.forward_calls[0]["cache_seq_indices"], (2,))
        self.assertEqual(engine.forward_calls[0]["row0_allowed"], (0, 1, 2))
        self.assertEqual(engine.forward_calls[1]["input_ids"], (4,))
        self.assertEqual(engine.forward_calls[1]["position_ids"], (3,))
        self.assertEqual(engine.forward_calls[1]["cache_seq_indices"], (3,))
        self.assertEqual(engine.forward_calls[1]["row0_allowed"], (0, 1, 2, 3))
        self.assertEqual(engine.forward_calls[2]["input_ids"], (5,))
        self.assertEqual(engine.forward_calls[2]["position_ids"], (4,))
        self.assertEqual(engine.forward_calls[2]["cache_seq_indices"], (4,))
        self.assertEqual(engine.forward_calls[2]["row0_allowed"], (0, 1, 2, 3, 4))
        self.assertTrue(result["metadata"]["graph_greedy_draft"])
        self.assertTrue(result["metadata"]["prefill_once"])
        self.assertFalse(result["metadata"]["greedy_kv_cache_reused"])
        self.assertTrue(result["metadata"]["greedy_kv_cache_seeded"])
        self.assertEqual(result["metadata"]["greedy_forward_kind"], "qwen3_graph_persistent_greedy")
        self.assertEqual(len(result["metadata"]["draft_token_forward_events"]), 3)
        self.assertEqual(len(result["metadata"]["draft_cache_forward_events"]), 1)
        self.assertTrue(result["metadata"]["draft_token_forward_events"][0]["prefill_once"])
        self.assertFalse(result["metadata"]["draft_token_forward_events"][1]["prefill_once"])

        cached_result = runner.generate_greedy_tokens_graph(
            prefix_ids=[1, 2, 3, 4, 5],
            max_tokens=1,
            request_id="req",
            runner_id="draft-graph",
        )

        self.assertEqual(cached_result["tokens"], [6])
        self.assertEqual(engine.reset_calls, 1)
        self.assertEqual(len(engine.prefill_calls), 1)
        self.assertEqual(len(engine.forward_calls), 4)
        self.assertEqual(engine.forward_calls[3]["input_ids"], (6,))
        self.assertEqual(engine.forward_calls[3]["position_ids"], (5,))
        self.assertTrue(cached_result["metadata"]["greedy_kv_cache_reused"])
        self.assertFalse(cached_result["metadata"]["prefill_once"])
        self.assertTrue(cached_result["metadata"]["greedy_kv_cache_seeded"])

    def test_qwen3_graph_sampled_draft_compacts_debug_metadata_but_keeps_sparse_q(self) -> None:
        """Graph sampled classic draft should keep q, not debug arrays."""
        from array import array
        import random
        import torch

        class FakeGraphEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls: list[dict[str, object]] = []
                self.forward_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                self.prefill_calls.append({"input_ids": tuple(int(value) for value in input_ids[0].tolist())})
                logits = torch.full((1, input_ids.shape[1], 16), -10.0, dtype=torch.float32)
                logits[0, -1, 3] = 10.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_calls.append({"input_ids": tuple(int(value) for value in input_ids[0].tolist())})
                next_token = 4 if len(self.forward_calls) == 1 else 5
                logits = torch.full((1, input_ids.shape[1], 16), -10.0, dtype=torch.float32)
                logits[0, -1, next_token] = 10.0
                return logits

        engine = FakeGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            max_len=8,
            max_graph_tokens=4,
            device="cpu",
        )

        result = runner.generate_sampled_tokens_graph(
            prefix_ids=[1, 2],
            max_tokens=2,
            request_id="req",
            proposal_id="proposal",
            runner_id="draft-graph",
            decoding={"mode": "sampling", "seed": 7, "temperature": 1.0, "top_k": 1},
            rng=random.Random(7),
            metadata={},
        )

        assert result is not None
        metadata = result["metadata"]
        self.assertEqual(result["tokens"], [3, 4])
        self.assertEqual(metadata["draft_distribution_format"], "sparse_flat_v1")
        self.assertEqual(metadata["draft_distribution_step_lengths"], [1, 1])
        self.assertIsInstance(metadata["draft_distribution_flat_indices"], array)
        self.assertIsInstance(metadata["draft_distribution_flat_values"], array)
        self.assertEqual(list(metadata["draft_distribution_flat_indices"]), [3, 4])
        self.assertEqual([round(float(value), 6) for value in metadata["draft_distribution_flat_values"]], [1.0, 1.0])
        self.assertTrue(metadata["graph_sampled_draft_debug_metadata_compacted"])
        self.assertTrue(metadata["graph_sampled_draft_debug_avoided_debug_array_build"])
        self.assertTrue(metadata["draft_sample_trace_compacted"])
        self.assertEqual(metadata["draft_sample_trace_token_ids"], [3, 4])
        self.assertNotIn("draft_sample_trace", metadata)
        self.assertNotIn("draft_token_probs", metadata)
        self.assertNotIn("draft_token_logprobs", metadata)
        self.assertEqual(engine.reset_calls, 1)
        self.assertEqual(len(engine.prefill_calls), 1)
        self.assertEqual(len(engine.forward_calls), 1)
        self.assertTrue(metadata["sampled_kv_cache_lazy_seeded"])
        self.assertFalse(metadata["sampled_kv_cache_seeded"])
        self.assertEqual(metadata["sampled_kv_cache_token_count"], 3)
        assert runner._greedy_draft_cache is not None
        self.assertEqual(runner._greedy_draft_cache["tokens"], (1, 2, 3))

    def test_qwen3_graph_sparse_topk_sampler_returns_typed_q_arrays(self) -> None:
        from array import array
        import random
        import torch

        from specplatform.model.qwen3_graph import _sample_sparse_topk_from_logits

        sample = _sample_sparse_topk_from_logits(
            torch,
            torch.tensor([-10.0, 10.0, 8.0]),
            decoding={"mode": "sampling", "temperature": 1.0, "top_k": 2, "top_p": 1.0},
            rng=random.Random(0),
            include_debug=True,
        )

        self.assertIsInstance(sample["indices"], array)
        self.assertIsInstance(sample["values"], array)
        self.assertEqual(list(sample["indices"]), [1, 2])
        self.assertEqual(sample["token_id"], 1)
        self.assertAlmostEqual(float(sample["token_prob"]), float(sample["values"][0]), places=6)

    def test_qwen3_graph_sampled_commit_replays_from_lazy_seeded_cache(self) -> None:
        import torch

        class FakeGraphEngine:
            def __init__(self) -> None:
                self.forward_calls: list[dict[str, object]] = []

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del cache_batch_indices, attention_mask
                self.forward_calls.append(
                    {
                        "input_ids": tuple(int(value) for value in input_ids[0].tolist()),
                        "position_ids": tuple(int(value) for value in position_ids[0].tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                    }
                )
                logits = torch.full((1, input_ids.shape[1], 16), -10.0, dtype=torch.float32)
                logits[0, -1, 7 + len(self.forward_calls)] = 10.0
                return logits

        engine = FakeGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            max_len=8,
            max_graph_tokens=4,
            device="cpu",
        )
        runner._greedy_draft_cache = {
            "cache_key": "draft-graph:req",
            "tokens": (1, 2, 3),
            "next_logits": torch.zeros(16),
            "request_id": "req",
            "runner_id": "draft-graph",
        }

        metadata = runner.commit_greedy_draft_acceptance(
            request_id="req",
            runner_id="draft-graph",
            prefix_ids=[1, 2],
            draft_tokens=[3, 4],
            accepted_tokens=[3, 4],
            bonus_token=9,
        )

        self.assertTrue(metadata["greedy_draft_accept_cache_commit"])
        self.assertTrue(metadata["retargeted_greedy_cache"])
        self.assertEqual(metadata["common_prefix_len"], 3)
        self.assertEqual(
            engine.forward_calls,
            [
                {"input_ids": (4,), "position_ids": (3,), "cache_seq_indices": (3,)},
                {"input_ids": (9,), "position_ids": (4,), "cache_seq_indices": (4,)},
            ],
        )
        assert runner._greedy_draft_cache is not None
        self.assertEqual(runner._greedy_draft_cache["tokens"], (1, 2, 3, 4, 9))

    def test_qwen3_graph_generate_tree_topk_graph_expands_frontier_with_kv_masks(self) -> None:
        """draft-side graph tree expansion should keep frontier KV positions and tree masks explicit."""
        import torch

        class FakeGraphEngine:
            def __init__(self) -> None:
                self.reset_calls = 0
                self.prefill_calls: list[dict[str, object]] = []
                self.forward_calls: list[dict[str, object]] = []

            def reset(self) -> None:
                self.reset_calls += 1

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                self.prefill_calls.append(
                    {
                        "input_ids": tuple(int(value) for value in input_ids[0].tolist()),
                        "position_ids": tuple(int(value) for value in position_ids[0].tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                    }
                )
                logits = torch.full((1, input_ids.shape[1], 16), -10.0, dtype=torch.float32)
                logits[0, -1, 2] = 10.0
                logits[0, -1, 3] = 9.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                self.forward_calls.append(
                    {
                        "input_ids": tuple(int(value) for value in input_ids[0].tolist()),
                        "position_ids": tuple(int(value) for value in position_ids[0].tolist()),
                        "cache_batch_indices": tuple(int(value) for value in cache_batch_indices.tolist()),
                        "cache_seq_indices": tuple(int(value) for value in cache_seq_indices.tolist()),
                        "row0_allowed": tuple(int(index) for index in torch.where(attention_mask[0, 0, 0] > 0)[0].tolist()),
                        "row1_allowed": tuple(int(index) for index in torch.where(attention_mask[0, 0, 1] > 0)[0].tolist()),
                    }
                )
                logits = torch.full((1, input_ids.shape[1], 16), -10.0, dtype=torch.float32)
                logits[0, 0, 4] = 10.0
                logits[0, 0, 5] = 9.0
                logits[0, 1, 6] = 10.0
                logits[0, 1, 7] = 9.0
                return logits

        engine = FakeGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            max_len=8,
            max_graph_tokens=4,
            device="cpu",
        )

        result = runner.generate_tree_topk_graph(
            prefix_ids=[1],
            max_depth=2,
            max_branches=2,
            max_nodes=6,
            request_id="req",
            runner_id="draft-graph",
        )

        tree = result["tree"]
        self.assertEqual(engine.reset_calls, 1)
        self.assertEqual(engine.prefill_calls[0]["input_ids"], (1,))
        self.assertEqual(engine.forward_calls[0]["input_ids"], (2, 3))
        self.assertEqual(engine.forward_calls[0]["cache_seq_indices"], (1, 2))
        self.assertEqual(engine.forward_calls[0]["row0_allowed"], (0, 1))
        self.assertEqual(engine.forward_calls[0]["row1_allowed"], (0, 2))
        self.assertEqual([node.token_id for node in tree.nodes], [2, 3, 4, 5, 6, 7])
        self.assertEqual([node.parent_id for node in tree.nodes], [None, None, 0, 0, 1, 1])
        self.assertTrue(result["metadata"]["graph_tree_draft"])
        self.assertEqual(result["metadata"]["tree_draft_backend"], "qwen3_graph_frontier")

    def test_qwen3_graph_generate_tree_topk_graph_uses_official_budget_pruning(self) -> None:
        """Graph tree draft should keep high-score incoming beams, not just BFS order."""
        import torch

        class FakeGraphEngine:
            def reset(self) -> None:
                return None

            def prefill(self, *, input_ids, position_ids, batch_idx, cache_seq_indices, attention_mask):
                del position_ids, batch_idx, cache_seq_indices, attention_mask
                logits = torch.full((1, input_ids.shape[1], 16), -10.0, dtype=torch.float32)
                logits[0, -1, 2] = 10.0
                logits[0, -1, 3] = 8.0
                return logits

            def forward(self, *, input_ids, position_ids, cache_batch_indices, cache_seq_indices, attention_mask):
                del position_ids, cache_batch_indices, cache_seq_indices, attention_mask
                self.forward_input_ids = tuple(int(value) for value in input_ids[0].tolist())
                logits = torch.full((1, input_ids.shape[1], 16), -10.0, dtype=torch.float32)
                logits[0, 0, 4] = 10.0
                logits[0, 0, 5] = 0.0
                logits[0, 1, 6] = 10.0
                logits[0, 1, 7] = 9.0
                return logits

        engine = FakeGraphEngine()
        runner = Qwen3GraphCausalLMRunner(
            runner_id="graph",
            tokenizer=SimpleNamespace(),
            model=SimpleNamespace(dtype=torch.float32),
            engine=engine,
            max_len=8,
            max_graph_tokens=4,
            device="cpu",
        )

        result = runner.generate_tree_topk_graph(
            prefix_ids=[1],
            max_depth=2,
            max_branches=2,
            max_nodes=4,
            request_id="req",
            runner_id="draft-graph",
        )

        tree = result["tree"]
        self.assertEqual(engine.forward_input_ids, (2, 3))
        self.assertEqual([node.token_id for node in tree.nodes], [2, 3, 4, 6])
        self.assertEqual([node.parent_id for node in tree.nodes], [None, None, 0, 1])
        self.assertTrue(result["metadata"]["official_budget_pruning"])
        self.assertEqual(len({node.node_id for node in tree.nodes}), len(tree.nodes))

    def test_transformers_batch_next_token_buckets_by_prefix_length(self) -> None:
        """变长 next-token batch 不应通过 padding 改变 greedy 语义。"""
        import torch

        class FakeModel:
            config = SimpleNamespace(pad_token_id=0, eos_token_id=0)

            def __init__(self) -> None:
                self.calls: list[tuple[list[list[int]], bool, bool]] = []

            def __call__(self, *, input_ids, attention_mask=None, position_ids=None):
                rows = [[int(value) for value in row] for row in input_ids.tolist()]
                self.calls.append((rows, attention_mask is not None, position_ids is not None))
                logits = torch.full((len(rows), len(rows[0]), 16), -10.0, dtype=torch.float32)
                for row_index, row in enumerate(rows):
                    logits[row_index, -1, (row[-1] + 1) % 16] = 10.0
                return SimpleNamespace(logits=logits)

        model = FakeModel()
        runner = TransformersCausalLMRunner(
            runner_id="hf",
            tokenizer=SimpleNamespace(pad_token_id=0),
            model=model,
            max_len=16,
            device="cpu",
        )

        token_ids = runner.greedy_next_tokens([[1, 2], [3, 4, 5], [6, 7]])

        self.assertEqual(token_ids, [3, 6, 8])
        self.assertEqual(
            model.calls,
            [
                ([[1, 2], [6, 7]], False, False),
                ([[3, 4, 5]], False, False),
            ],
        )

    def test_transformers_linear_verify_batch_uses_causal_safe_prefixes(self) -> None:
        """linear verify 应只用每个位置真实可见的 prefix 做 batch。"""
        import torch

        class FakeModel:
            config = SimpleNamespace(pad_token_id=0, eos_token_id=0)

            def __init__(self) -> None:
                self.calls: list[list[list[int]]] = []

            def __call__(self, *, input_ids, attention_mask=None, position_ids=None):
                rows = [[int(value) for value in row] for row in input_ids.tolist()]
                self.calls.append(rows)
                logits = torch.full((len(rows), len(rows[0]), 16), -10.0, dtype=torch.float32)
                for row_index, row in enumerate(rows):
                    for position, token_id in enumerate(row):
                        logits[row_index, position, (token_id + 1) % 16] = 10.0
                return SimpleNamespace(logits=logits)

        model = FakeModel()
        runner = TransformersCausalLMRunner(
            runner_id="hf",
            tokenizer=SimpleNamespace(pad_token_id=0),
            model=model,
            max_len=16,
            device="cpu",
        )

        outputs = runner.linear_verify_batch(
            [
                LinearForwardInput(prefix_ids=[1, 2], draft_tokens=[3], allow_bonus=True),
                LinearForwardInput(prefix_ids=[4, 5, 6], draft_tokens=[7], allow_bonus=True),
                LinearForwardInput(prefix_ids=[8, 9], draft_tokens=[10], allow_bonus=False),
            ]
        )

        self.assertEqual(
            model.calls,
            [
                [[1, 2], [8, 9]],
                [[1, 2, 3], [4, 5, 6]],
                [[4, 5, 6, 7]],
            ],
        )
        self.assertEqual(outputs[0].draft_target_tokens, [3])
        self.assertEqual(outputs[0].bonus_token, 4)
        self.assertEqual(outputs[1].draft_target_tokens, [7])
        self.assertEqual(outputs[1].bonus_token, 8)
        self.assertEqual(outputs[2].draft_target_tokens, [10])
        self.assertIsNone(outputs[2].bonus_token)
        self.assertEqual(outputs[0].metadata["linear_forward_batch_kind"], "linear_prefix_batch")
        self.assertTrue(outputs[0].metadata["causal_safe_prefix_batch"])

    def test_cached_transformers_runner_reuses_longest_prefix_past(self) -> None:
        """HF cached runner 应复用最长 prefix cache，只 forward 新增 token。"""
        import torch

        class FakeModel:
            def __init__(self) -> None:
                self.calls: list[tuple[tuple[int, ...], tuple[int, ...] | None, bool]] = []

            def __call__(self, *, input_ids, past_key_values=None, use_cache=False):
                input_tuple = tuple(int(value) for value in input_ids[0].tolist())
                self.calls.append((input_tuple, past_key_values, bool(use_cache)))
                full_prefix = tuple(past_key_values or ()) + input_tuple
                logits = torch.full((1, len(input_tuple), 6), -10.0, dtype=torch.float32)
                logits[0, -1, (full_prefix[-1] + 1) % 6] = 10.0
                return SimpleNamespace(logits=logits, past_key_values=full_prefix)

        model = FakeModel()
        runner = CachedTransformersCausalLMRunner(
            runner_id="cached",
            tokenizer=object(),
            model=model,
            max_len=16,
            device="cpu",
        )

        first = runner.next_token_topk([1], 2)
        second = runner.next_token_topk([1, 2], 2)

        self.assertEqual([call[0] for call in model.calls], [(1,), (2,)])
        self.assertIsNone(model.calls[0][1])
        self.assertEqual(model.calls[1][1], (1,))
        self.assertTrue(all(call[2] for call in model.calls))
        self.assertEqual(first[0].token_id, 2)
        self.assertEqual(second[0].token_id, 3)
        capabilities = runner.backend_capabilities().to_dict()
        self.assertEqual(capabilities["backend_name"], "hf_cached")
        self.assertTrue(capabilities["supports_batched_next_token"])
        self.assertTrue(capabilities["supports_tree_attention"])
        self.assertTrue(capabilities["supports_kv_cache"])

    def test_cached_transformers_greedy_uses_kv_cache_with_explicit_positions(self) -> None:
        """target-only greedy baseline 在 cached runner 中使用显式 position 的 KV 路径。"""
        import torch

        class FakeModel:
            config = SimpleNamespace(pad_token_id=0, eos_token_id=0)

            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def __call__(
                self,
                *,
                input_ids,
                past_key_values=None,
                use_cache=False,
                attention_mask=None,
                position_ids=None,
                cache_position=None,
            ):
                input_tuple = tuple(int(value) for value in input_ids[0].tolist())
                self.calls.append(
                    {
                        "input_ids": input_tuple,
                        "past": past_key_values,
                        "use_cache": bool(use_cache),
                        "attention_mask": None
                        if attention_mask is None
                        else tuple(int(value) for value in attention_mask.shape),
                        "position_ids": None
                        if position_ids is None
                        else tuple(int(value) for value in position_ids[0].tolist()),
                        "cache_position": None
                        if cache_position is None
                        else tuple(int(value) for value in cache_position.tolist()),
                    }
                )
                logits = torch.full((1, len(input_tuple), 8), -10.0, dtype=torch.float32)
                logits[0, -1, (input_tuple[-1] + 1) % 8] = 10.0
                return SimpleNamespace(logits=logits, past_key_values=input_tuple)

        model = FakeModel()
        runner = CachedTransformersCausalLMRunner(
            runner_id="cached",
            tokenizer=object(),
            model=model,
            max_len=16,
            device="cpu",
        )

        first = runner.greedy_next_token([1, 2, 3])
        second = runner.greedy_next_token([1, 2, 3, 4])

        self.assertEqual(first, 4)
        self.assertEqual(second, 5)
        self.assertEqual(model.calls[0]["input_ids"], (1, 2, 3))
        self.assertIsNone(model.calls[0]["past"])
        self.assertEqual(model.calls[0]["attention_mask"], (1, 1, 3, 3))
        self.assertEqual(model.calls[0]["position_ids"], (0, 1, 2))
        self.assertEqual(model.calls[0]["cache_position"], (0, 1, 2))
        self.assertEqual(model.calls[1]["input_ids"], (4,))
        self.assertEqual(model.calls[1]["past"], (1, 2, 3))
        self.assertEqual(model.calls[1]["attention_mask"], (1, 1, 1, 4))
        self.assertEqual(model.calls[1]["position_ids"], (3,))
        self.assertEqual(model.calls[1]["cache_position"], (3,))

    def test_cached_transformers_linear_verify_reuses_prefix_kv(self) -> None:
        """cached linear verify 应复用 prefix KV，并只 forward draft tail。"""
        import torch

        class FakeModel:
            def __init__(self) -> None:
                self.calls: list[tuple[tuple[int, ...], tuple[int, ...] | None, bool]] = []

            def __call__(self, *, input_ids, past_key_values=None, use_cache=False):
                input_tuple = tuple(int(value) for value in input_ids[0].tolist())
                self.calls.append((input_tuple, past_key_values, bool(use_cache)))
                base = tuple(past_key_values or ())
                full_prefix = base + input_tuple
                logits = torch.full((1, len(input_tuple), 8), -10.0, dtype=torch.float32)
                for position in range(len(input_tuple)):
                    partial = base + input_tuple[: position + 1]
                    logits[0, position, (partial[-1] + 1) % 8] = 10.0
                return SimpleNamespace(logits=logits, past_key_values=full_prefix)

        model = FakeModel()
        runner = CachedTransformersCausalLMRunner(
            runner_id="cached",
            tokenizer=object(),
            model=model,
            max_len=16,
            device="cpu",
        )

        first = runner.linear_verify_batch(
            [
                LinearForwardInput(
                    prefix_ids=[1],
                    draft_tokens=[2, 3],
                    allow_bonus=True,
                )
            ]
        )[0]
        second = runner.linear_verify_batch(
            [
                LinearForwardInput(
                    prefix_ids=[1, 2, 3],
                    draft_tokens=[4],
                    allow_bonus=True,
                )
            ]
        )[0]

        self.assertEqual(first.draft_target_tokens, [2, 3])
        self.assertEqual(first.bonus_token, 4)
        self.assertEqual(first.metadata["prefix_cache_hit"], False)
        self.assertEqual(first.metadata["prefix_forward_call_count"], 1)
        self.assertEqual(first.metadata["tail_forward_call_count"], 1)
        self.assertEqual(second.draft_target_tokens, [4])
        self.assertEqual(second.bonus_token, 5)
        self.assertEqual(second.metadata["prefix_cache_hit"], True)
        self.assertEqual(second.metadata["prefix_forward_call_count"], 0)
        self.assertEqual(second.metadata["tail_forward_call_count"], 1)
        self.assertEqual([call[0] for call in model.calls], [(1,), (2, 3), (4,)])
        self.assertIsNone(model.calls[0][1])
        self.assertEqual(model.calls[1][1], (1,))
        self.assertEqual(model.calls[2][1], (1, 2, 3))
        self.assertTrue(all(call[2] for call in model.calls))

    def test_cached_transformers_linear_verify_passes_explicit_tail_positions(self) -> None:
        """cached tail forward 应显式传入 attention/position/cache_position。"""
        import torch

        class FakeModel:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def __call__(
                self,
                *,
                input_ids,
                past_key_values=None,
                use_cache=False,
                attention_mask=None,
                position_ids=None,
                cache_position=None,
            ):
                input_tuple = tuple(int(value) for value in input_ids[0].tolist())
                base = tuple(past_key_values or ())
                self.calls.append(
                    {
                        "input_ids": input_tuple,
                        "past": past_key_values,
                        "use_cache": bool(use_cache),
                        "attention_mask": None
                        if attention_mask is None
                        else tuple(int(value) for value in attention_mask.shape),
                        "position_ids": None
                        if position_ids is None
                        else tuple(int(value) for value in position_ids[0].tolist()),
                        "cache_position": None
                        if cache_position is None
                        else tuple(int(value) for value in cache_position.tolist()),
                    }
                )
                full_prefix = base + input_tuple
                logits = torch.full((1, len(input_tuple), 16), -10.0, dtype=torch.float32)
                for position in range(len(input_tuple)):
                    partial = base + input_tuple[: position + 1]
                    logits[0, position, (partial[-1] + 1) % 16] = 10.0
                return SimpleNamespace(logits=logits, past_key_values=full_prefix)

        model = FakeModel()
        runner = CachedTransformersCausalLMRunner(
            runner_id="cached",
            tokenizer=object(),
            model=model,
            max_len=16,
            device="cpu",
        )

        output = runner.linear_verify_batch(
            [LinearForwardInput(prefix_ids=[1, 2, 3], draft_tokens=[4, 5], allow_bonus=True)]
        )[0]

        self.assertEqual(output.draft_target_tokens, [4, 5])
        self.assertEqual(output.bonus_token, 6)
        self.assertEqual(model.calls[0]["attention_mask"], (1, 1, 3, 3))
        self.assertEqual(model.calls[0]["position_ids"], (0, 1, 2))
        self.assertEqual(model.calls[0]["cache_position"], (0, 1, 2))
        self.assertEqual(model.calls[1]["attention_mask"], (1, 1, 2, 5))
        self.assertEqual(model.calls[1]["position_ids"], (3, 4))
        self.assertEqual(model.calls[1]["cache_position"], (3, 4))

    def test_cached_transformers_linear_verify_clones_mutable_prefix_cache(self) -> None:
        """HF mutable cache 复用前必须 clone，否则 prefix cache 会被 draft tail 污染。"""
        import torch

        class MutablePast:
            def __init__(self, tokens: tuple[int, ...]) -> None:
                self.tokens = list(tokens)

            def __deepcopy__(self, memo) -> "MutablePast":
                del memo
                return MutablePast(tuple(self.tokens))

        class FakeModel:
            def __init__(self) -> None:
                self.calls: list[tuple[tuple[int, ...], tuple[int, ...] | None]] = []

            def __call__(self, *, input_ids, past_key_values=None, use_cache=False):
                del use_cache
                input_tuple = tuple(int(value) for value in input_ids[0].tolist())
                past_before = None if past_key_values is None else tuple(past_key_values.tokens)
                self.calls.append((input_tuple, past_before))
                if past_key_values is not None:
                    past_key_values.tokens.extend(input_tuple)
                    full_prefix = tuple(past_key_values.tokens)
                else:
                    full_prefix = input_tuple
                logits = torch.full((1, len(input_tuple), 16), -10.0, dtype=torch.float32)
                for position in range(len(input_tuple)):
                    partial = full_prefix[: len(full_prefix) - len(input_tuple) + position + 1]
                    logits[0, position, (partial[-1] + 1) % 16] = 10.0
                return SimpleNamespace(logits=logits, past_key_values=MutablePast(full_prefix))

        model = FakeModel()
        runner = CachedTransformersCausalLMRunner(
            runner_id="cached",
            tokenizer=object(),
            model=model,
            max_len=16,
            device="cpu",
        )

        first = runner.linear_verify_batch(
            [LinearForwardInput(prefix_ids=[1, 2, 3], draft_tokens=[4, 5], allow_bonus=True)]
        )[0]
        second = runner.linear_verify_batch(
            [LinearForwardInput(prefix_ids=[1, 2, 3], draft_tokens=[4, 5], allow_bonus=True)]
        )[0]

        self.assertEqual(first.draft_target_tokens, [4, 5])
        self.assertEqual(first.bonus_token, 6)
        self.assertEqual(second.draft_target_tokens, [4, 5])
        self.assertEqual(second.bonus_token, 6)
        self.assertEqual(model.calls[1], ((4, 5), (1, 2, 3)))
        self.assertEqual(model.calls[2], ((4, 5), (1, 2, 3)))
        self.assertEqual(runner._prefix_cache[(1, 2, 3)][0].tokens, [1, 2, 3])

    def test_qwen3_graph_attention_trims_fully_masked_kv_tail_when_enabled(self) -> None:
        """Target graph attention can drop invisible KV tail columns before SDPA."""
        import torch

        from specplatform.model.qwen3_graph_backend.qwen3 import _maybe_trim_masked_kv

        key_states = torch.arange(12, dtype=torch.float32).reshape(1, 2, 6, 1)
        value_states = key_states + 100
        attention_mask = torch.full((1, 1, 2, 6), float("-inf"), dtype=torch.float32)
        attention_mask[..., :4] = 0.0

        with patch.dict("os.environ", {"SPECPLATFORM_QWEN3_GRAPH_TRIM_MASKED_KV": "1"}):
            trimmed_key, trimmed_value, trimmed_mask = _maybe_trim_masked_kv(
                key_states,
                value_states,
                attention_mask,
            )

        self.assertEqual(tuple(trimmed_key.shape), (1, 2, 4, 1))
        self.assertEqual(tuple(trimmed_value.shape), (1, 2, 4, 1))
        self.assertEqual(tuple(trimmed_mask.shape), (1, 1, 2, 4))
        self.assertTrue(torch.equal(trimmed_key, key_states[..., :4, :]))

        with patch.dict("os.environ", {"SPECPLATFORM_QWEN3_GRAPH_TRIM_MASKED_KV": "0"}):
            untrimmed_key, untrimmed_value, untrimmed_mask = _maybe_trim_masked_kv(
                key_states,
                value_states,
                attention_mask,
            )

        self.assertEqual(tuple(untrimmed_key.shape), tuple(key_states.shape))
        self.assertEqual(tuple(untrimmed_value.shape), tuple(value_states.shape))
        self.assertEqual(tuple(untrimmed_mask.shape), tuple(attention_mask.shape))


if __name__ == "__main__":
    unittest.main()
