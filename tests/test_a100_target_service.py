"""A100 target service helper tests."""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

from specplatform.verification import GreedyGenerateRequest, LinearVerifyRequest, SamplingLinearVerifier


def _load_service_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "a100_target_service.py"
    spec = importlib.util.spec_from_file_location("a100_target_service", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load a100_target_service.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


class A100TargetServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.service = _load_service_module()

    @patch.dict("os.environ", {"SPECPLATFORM_TARGET_ONLY_GRAPH_GREEDY": "1"}, clear=False)
    def test_graph_greedy_path_uses_cached_target_generation_when_enabled(self) -> None:
        class GraphModel:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            def generate_greedy_tokens_graph(self, **kwargs: Any) -> dict[str, Any]:
                self.calls.append(dict(kwargs))
                return {
                    "tokens": [4, 5, 6],
                    "metadata": {
                        "graph_greedy_draft": True,
                        "greedy_forward_kind": "qwen3_graph_persistent_greedy",
                        "draft_token_forward_events": [
                            {"duration_ms": 1.0, "prefix_len": 2, "token_id": 4},
                            {"duration_ms": 2.0, "prefix_len": 3, "token_id": 5},
                            {"duration_ms": 3.0, "prefix_len": 4, "token_id": 6},
                        ],
                        "draft_cache_forward_events": [{"duration_ms": 0.5}],
                    },
                }

        model = GraphModel()
        response = self.service._generate_greedy(
            SimpleNamespace(model=model),
            GreedyGenerateRequest(
                request_id="req-1",
                prefix_ids=[1, 2],
                max_new_tokens=3,
                eos_token_ids=[5],
                metadata={"batch_id": "batch-1"},
            ),
        )

        self.assertEqual(response.generated_tokens, [4, 5])
        self.assertEqual(response.stop_reason, "eos")
        self.assertEqual(model.calls[0]["runner_id"], "target-only")
        self.assertEqual(model.calls[0]["metadata"]["disable_graph_greedy_kv_reuse"], True)
        self.assertEqual(response.metadata["target_only_backend"], "target_only_kv_decode")
        self.assertEqual(response.metadata["target_only_kv_backend"], "qwen3_graph_cached")
        self.assertTrue(response.metadata["target_only_kv_decode"])
        self.assertFalse(response.metadata["graph_greedy_draft"])
        self.assertEqual(response.metadata["target_only_dropped_after_eos"], 1)
        self.assertNotIn("draft_token_forward_events", response.metadata)
        self.assertNotIn("draft_cache_forward_events", response.metadata)
        events = response.timing["target_forward_events"]
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0]["kind"], "target_only_graph_greedy")
        self.assertFalse(events[0]["graph_greedy_draft"])
        self.assertAlmostEqual(response.timing["target_forward_total_ms"], 3.0)
        self.assertEqual(response.timing["target_generate_mode"], "target_only_kv_decode")

    def test_target_only_kv_decode_baseline_uses_graph_generator(self) -> None:
        class GraphModel:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            def generate_greedy_tokens_graph(self, **kwargs: Any) -> dict[str, Any]:
                self.calls.append(dict(kwargs))
                return {
                    "tokens": [11, 12],
                    "metadata": {
                        "draft_token_forward_events": [
                            {"duration_ms": 1.5, "prefix_len": 2, "token_id": 11},
                            {"duration_ms": 1.0, "prefix_len": 3, "token_id": 12},
                        ],
                    },
                }

            def greedy_next_token(self, prefix_ids: list[int]) -> int:
                del prefix_ids
                raise AssertionError("target_only_kv_decode must not call greedy_next_token")

        model = GraphModel()
        response = self.service._generate_greedy(
            SimpleNamespace(model=model),
            GreedyGenerateRequest(
                request_id="req-kv",
                prefix_ids=[1, 2],
                max_new_tokens=2,
                eos_token_ids=[],
                metadata={"target_only_baseline": "target_only_kv_decode"},
            ),
        )

        self.assertEqual(response.generated_tokens, [11, 12])
        self.assertEqual(model.calls[0]["request_id"], "req-kv")
        self.assertEqual(response.metadata["target_only_backend"], "target_only_kv_decode")
        self.assertEqual(response.metadata["target_only_kv_backend"], "qwen3_graph_cached")
        self.assertTrue(response.metadata["target_only_cache_decode"])
        self.assertEqual(response.timing["target_generate_mode"], "target_only_kv_decode")

    def test_graph_greedy_path_is_disabled_by_default(self) -> None:
        class GraphModel:
            def __init__(self) -> None:
                self.graph_calls: list[dict[str, Any]] = []
                self.loop_tokens = [9, 10]

            def generate_greedy_tokens_graph(self, **kwargs: Any) -> dict[str, Any]:
                self.graph_calls.append(dict(kwargs))
                return {"tokens": [4, 5], "metadata": {}}

            def greedy_next_token(self, prefix_ids: list[int]) -> int:
                return self.loop_tokens.pop(0)

        model = GraphModel()
        response = self.service._generate_greedy(
            SimpleNamespace(model=model),
            GreedyGenerateRequest(
                request_id="req-loop",
                prefix_ids=[1],
                max_new_tokens=2,
                eos_token_ids=[],
            ),
        )

        self.assertEqual(response.generated_tokens, [9, 10])
        self.assertEqual(model.graph_calls, [])
        self.assertEqual(response.metadata["target_only_backend"], "greedy_next_token_loop")

    def test_plain_hf_full_prefill_target_only_uses_underlying_hf_model(self) -> None:
        import torch

        class PlainModel:
            def __init__(self) -> None:
                self.calls: list[tuple[list[list[int]], bool]] = []

            def __call__(self, *, input_ids: Any, use_cache: bool = False) -> Any:
                self.calls.append((input_ids.detach().cpu().tolist(), bool(use_cache)))
                token_id = 3 if len(self.calls) == 1 else 4
                logits = torch.full((1, int(input_ids.shape[1]), 5), -100.0)
                logits[0, -1, token_id] = 100.0
                return SimpleNamespace(logits=logits)

        class Runner:
            def __init__(self) -> None:
                self.model = PlainModel()
                self.device = "cpu"

            def greedy_next_token(self, prefix_ids: list[int]) -> int:
                del prefix_ids
                raise AssertionError("plain_hf_full_prefill must not call greedy_next_token")

            def generate_greedy_tokens_graph(self, **kwargs: Any) -> dict[str, Any]:
                del kwargs
                raise AssertionError("plain_hf_full_prefill must not call qwen3 graph generation")

        runner = Runner()
        response = self.service._generate_greedy(
            SimpleNamespace(model=runner),
            GreedyGenerateRequest(
                request_id="req-plain",
                prefix_ids=[1, 2],
                max_new_tokens=2,
                eos_token_ids=[],
                metadata={"target_only_baseline": "plain_hf_full_prefill"},
            ),
        )

        self.assertEqual(response.generated_tokens, [3, 4])
        self.assertEqual(runner.model.calls, [([[1, 2]], False), ([[1, 2, 3]], False)])
        self.assertEqual(response.metadata["target_only_backend"], "plain_hf_full_prefill")
        self.assertFalse(response.metadata["target_only_cache_decode"])
        self.assertFalse(response.metadata["target_only_uses_qwen3_graph"])
        self.assertEqual(response.timing["target_generate_mode"], "plain_hf_full_prefill")

    def test_non_graph_greedy_path_keeps_loop_fallback(self) -> None:
        class LoopModel:
            def __init__(self) -> None:
                self.tokens = [7, 8]

            def greedy_next_token(self, prefix_ids: list[int]) -> int:
                return self.tokens.pop(0)

        response = self.service._generate_greedy(
            SimpleNamespace(model=LoopModel()),
            GreedyGenerateRequest(
                request_id="req-2",
                prefix_ids=[1],
                max_new_tokens=2,
                eos_token_ids=[],
            ),
        )

        self.assertEqual(response.generated_tokens, [7, 8])
        self.assertEqual(response.metadata["target_only_backend"], "greedy_next_token_loop")
        self.assertFalse(response.metadata["target_only_cache_decode"])

    def test_sampling_linear_request_is_detected_from_decoding_payload(self) -> None:
        request = LinearVerifyRequest(
            request_id="req-1",
            proposal_id="p1",
            prefix_ids=[1],
            draft_tokens=[2],
            decoding={"mode": "sampling", "temperature": 0.7, "seed": 11},
        )

        self.assertTrue(self.service._is_sampling_linear_request(request))

        greedy_request = LinearVerifyRequest(
            request_id="req-2",
            proposal_id="p2",
            prefix_ids=[1],
            draft_tokens=[2],
            decoding={"mode": "greedy"},
        )
        self.assertFalse(self.service._is_sampling_linear_request(greedy_request))

    def test_sampling_linear_verifier_returns_correction_metadata(self) -> None:
        class TargetModel:
            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                return [10.0, -math.inf, -math.inf]

        verifier = SamplingLinearVerifier(model=TargetModel())
        response = verifier.verify_request(
            LinearVerifyRequest(
                request_id="req-1",
                proposal_id="p1",
                prefix_ids=[1],
                draft_tokens=[1],
                decoding={"mode": "sampling", "seed": 5},
            )
        )

        self.assertEqual(response.accepted_prefix_len, 0)
        self.assertEqual(response.bonus_token, 0)
        self.assertTrue(response.metadata["sampling_correction"])
        self.assertFalse(response.metadata["single_run_token_match_required"])
        self.assertTrue(response.metadata["fixed_seed_reproducible"])


if __name__ == "__main__":
    unittest.main()
