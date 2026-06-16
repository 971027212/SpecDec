"""A100 target service helper tests."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import threading
import unittest
from array import array
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import patch

from specplatform.core import CandidateProposal
from specplatform.verification import (
    BatchVerifyItem,
    BatchVerifyRequest,
    BatchVerifyResponse,
    BatchVerifyResultItem,
    GreedyGenerateRequest,
    JSON_CONTENT_TYPE,
    LinearVerifyRequest,
    LinearVerifyResponse,
    SamplingLinearVerifier,
    VerifyRequestTransport,
)
from specplatform.verification.binary_q import (
    BINARY_Q_CONTENT_TYPE,
    decode_batch_request_binary_q,
    decode_linear_request_binary_q,
    decode_sparse_binary_distribution_flat,
    decode_sparse_binary_distribution_metadata,
    decode_sparse_flat_distribution_metadata,
    encode_batch_request_binary_q,
    encode_linear_request_binary_q,
)
from specplatform.verification.http_client import HttpLinearVerifierClient


def _load_service_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "a100_target_service.py"
    spec = importlib.util.spec_from_file_location("a100_target_service", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load a100_target_service.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


def _load_probe_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "probe_target_backend_modes.py"
    spec = importlib.util.spec_from_file_location("probe_target_backend_modes", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load probe_target_backend_modes.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


class A100TargetServiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.service = _load_service_module()
        cls.probe = _load_probe_module()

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

    def test_target_only_sampling_baseline_samples_from_target_distribution(self) -> None:
        class SamplingModel:
            def __init__(self) -> None:
                self.prefixes: list[list[int]] = []

            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                self.prefixes.append(list(prefix_ids))
                token_id = 1 if len(self.prefixes) == 1 else 2
                logits = [-100.0, -100.0, -100.0]
                logits[token_id] = 100.0
                return logits

            def greedy_next_token(self, prefix_ids: list[int]) -> int:
                del prefix_ids
                raise AssertionError("target_only_sampling must not call greedy_next_token")

        model = SamplingModel()
        response = self.service._generate_greedy(
            SimpleNamespace(model=model),
            GreedyGenerateRequest(
                request_id="req-sampling",
                prefix_ids=[0],
                max_new_tokens=3,
                eos_token_ids=[2],
                metadata={
                    "target_only_baseline": "target_only_sampling",
                    "decoding": {"mode": "sampling", "seed": 17, "temperature": 1.0},
                },
            ),
        )

        self.assertEqual(response.generated_tokens, [1, 2])
        self.assertEqual(response.stop_reason, "eos")
        self.assertEqual(model.prefixes, [[0], [0, 1]])
        self.assertEqual(response.metadata["target_only_backend"], "target_only_sampling")
        self.assertTrue(response.metadata["target_only_sampling"])
        self.assertEqual(response.metadata["decoding"]["mode"], "sampling")
        self.assertEqual(response.metadata["decoding"]["seed"], 17)
        self.assertTrue(response.metadata["fixed_seed_reproducible"])
        self.assertEqual(response.metadata["sampling_trace"][0]["token_id"], 1)
        self.assertEqual(response.timing["target_generate_mode"], "target_only_sampling")
        self.assertEqual([event["kind"] for event in response.timing["target_forward_events"]], ["target_only_sampling", "target_only_sampling"])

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

    def test_health_capabilities_advertise_official_classic_sampling(self) -> None:
        components = self.service.TargetVerifyComponents(
            greedy_linear_verifier=SimpleNamespace(),
            sampling_linear_verifier=SimpleNamespace(backend_name="sampling"),
            tree_verifier=SimpleNamespace(),
        )

        capabilities = self.service._classic_spec_official_sampling_capabilities(components)

        self.assertTrue(capabilities["classic_spec_official_sampling"])
        self.assertTrue(capabilities["supports_sampling_linear_verify"])
        self.assertTrue(capabilities["supports_sampling_parallel_target_verify"])
        self.assertTrue(capabilities["supports_target_only_sampling"])
        self.assertTrue(capabilities["supports_correction_token_schema"])
        self.assertTrue(capabilities["supports_sparse_draft_distributions"])
        self.assertTrue(capabilities["supports_binary_sparse_draft_distributions"])

    def test_classic_sampling_probe_payloads_cover_sampling_and_sparse_q(self) -> None:
        target_only = self.probe._target_only_sampling_probe_payload()
        verify = self.probe._classic_sampling_verify_probe_payload(vocab_size=151936)
        batch_verify = self.probe._classic_sampling_batch_verify_probe_payload(vocab_size=151936)

        self.assertEqual(target_only["metadata"]["target_only_baseline"], "target_only_sampling")
        self.assertEqual(target_only["metadata"]["decoding"]["mode"], "sampling")
        self.assertEqual(verify["decoding"]["mode"], "sampling")
        self.assertEqual(verify["metadata"]["draft_distribution_format"], "sparse_nonzero")
        self.assertEqual(verify["metadata"]["draft_distribution_vocab_size"], 151936)
        self.assertEqual(verify["metadata"]["draft_token_distribution_indices"], [[0]])
        self.assertEqual(verify["metadata"]["draft_token_distribution_values"], [[1.0]])
        self.assertEqual(len(batch_verify["items"]), 2)
        self.assertTrue(all(item["kind"] == "linear" for item in batch_verify["items"]))

    def test_sparse_q_binary_codec_round_trips_sampling_request(self) -> None:
        request = LinearVerifyRequest(
            request_id="binary-q-req",
            proposal_id="binary-q-p0",
            prefix_ids=[1],
            draft_tokens=[0],
            allow_bonus=False,
            decoding={"mode": "sampling", "seed": 5},
            metadata={
                "draft_distribution_format": "sparse_nonzero",
                "draft_distribution_vocab_size": 2,
                "draft_token_distribution_indices": [[0, 1]],
                "draft_token_distribution_values": [[0.5, 0.5]],
            },
        )

        body = encode_linear_request_binary_q(request)
        self.assertIsInstance(body, bytes)
        decoded = decode_linear_request_binary_q(body)
        binary_flat = decode_sparse_binary_distribution_flat(decoded.metadata)
        binary_sparse = decode_sparse_binary_distribution_metadata(decoded.metadata)

        self.assertEqual(decoded.metadata["draft_distribution_format"], "sparse_binary_v1")
        self.assertTrue(decoded.metadata["draft_distribution_binary_transport"])
        self.assertIsNotNone(binary_flat)
        assert binary_flat is not None
        lengths, flat_indices, flat_values = binary_flat
        self.assertEqual(lengths, [2])
        self.assertEqual(list(flat_indices), [0, 1])
        self.assertEqual([round(float(value), 6) for value in flat_values], [0.5, 0.5])
        self.assertEqual(binary_sparse, ([[0, 1]], [[0.5, 0.5]]))

        class TargetModel:
            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                del prefix_ids
                return [-math.inf, 10.0]

        response = SamplingLinearVerifier(model=TargetModel()).verify_request(decoded)
        self.assertEqual(response.accepted_prefix_len, 0)
        self.assertEqual(response.correction_token, 1)
        self.assertEqual(response.metadata["sampling_trace"][0]["draft_prob"], 0.5)

    def test_sparse_flat_q_binary_codec_round_trips_sampling_request(self) -> None:
        request = LinearVerifyRequest(
            request_id="flat-q-req",
            proposal_id="flat-q-p0",
            prefix_ids=[1],
            draft_tokens=[0, 1],
            allow_bonus=False,
            decoding={"mode": "sampling", "seed": 5},
            metadata={
                "draft_distribution_format": "sparse_flat_v1",
                "draft_distribution_vocab_size": 2,
                "draft_distribution_step_lengths": [2, 1],
                "draft_distribution_flat_indices": [0, 1, 1],
                "draft_distribution_flat_values": [0.5, 0.5, 1.0],
            },
        )

        self.assertEqual(
            decode_sparse_flat_distribution_metadata(request.metadata),
            ([[0, 1], [1]], [[0.5, 0.5], [1.0]]),
        )
        body = encode_linear_request_binary_q(request)
        self.assertIsInstance(body, bytes)
        decoded = decode_linear_request_binary_q(body)
        binary_flat = decode_sparse_binary_distribution_flat(decoded.metadata)
        binary_sparse = decode_sparse_binary_distribution_metadata(decoded.metadata)

        self.assertEqual(decoded.metadata["draft_distribution_format"], "sparse_binary_v1")
        self.assertEqual(decoded.metadata["draft_distribution_original_format"], "sparse_flat_v1")
        self.assertTrue(decoded.metadata["draft_distribution_binary_transport"])
        self.assertIsInstance(decoded.metadata["draft_distribution_binary"]["indices"], memoryview)
        self.assertIsInstance(decoded.metadata["draft_distribution_binary"]["values"], memoryview)
        self.assertNotIn("draft_distribution_flat_indices", decoded.metadata)
        self.assertIsNotNone(binary_flat)
        assert binary_flat is not None
        lengths, flat_indices, flat_values = binary_flat
        self.assertEqual(lengths, [2, 1])
        self.assertEqual(list(flat_indices), [0, 1, 1])
        self.assertEqual([round(float(value), 6) for value in flat_values], [0.5, 0.5, 1.0])
        self.assertEqual(binary_sparse, ([[0, 1], [1]], [[0.5, 0.5], [1.0]]))

        class TargetModel:
            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                return [-math.inf, 10.0] if len(prefix_ids) == 1 else [-math.inf, 10.0]

        response = SamplingLinearVerifier(model=TargetModel()).verify_request(request)
        self.assertEqual(response.metadata["sampling_trace"][0]["draft_prob"], 0.5)

    def test_sparse_flat_q_binary_codec_accepts_typed_arrays(self) -> None:
        request = LinearVerifyRequest(
            request_id="flat-q-array-req",
            proposal_id="flat-q-array-p0",
            prefix_ids=[1],
            draft_tokens=[0, 1],
            allow_bonus=False,
            decoding={"mode": "sampling", "seed": 5},
            metadata={
                "draft_distribution_format": "sparse_flat_v1",
                "draft_distribution_vocab_size": 2,
                "draft_distribution_step_lengths": [2, 1],
                "draft_distribution_flat_indices": array("i", [0, 1, 1]),
                "draft_distribution_flat_values": array("f", [0.5, 0.5, 1.0]),
            },
        )

        body = encode_linear_request_binary_q(request)
        self.assertIsInstance(body, bytes)
        decoded = decode_linear_request_binary_q(body)
        binary_flat = decode_sparse_binary_distribution_flat(decoded.metadata)

        self.assertEqual(decoded.metadata["draft_distribution_format"], "sparse_binary_v1")
        self.assertEqual(decoded.metadata["draft_distribution_original_format"], "sparse_flat_v1")
        self.assertNotIn("draft_distribution_flat_indices", decoded.metadata)
        self.assertNotIn("draft_distribution_flat_values", decoded.metadata)
        self.assertIsNotNone(binary_flat)
        assert binary_flat is not None
        lengths, flat_indices, flat_values = binary_flat
        self.assertEqual(lengths, [2, 1])
        self.assertEqual(list(flat_indices), [0, 1, 1])
        self.assertEqual([round(float(value), 6) for value in flat_values], [0.5, 0.5, 1.0])

    def test_sparse_flat_q_binary_codec_round_trips_batch_request(self) -> None:
        batch_request = BatchVerifyRequest(
            batch_id="flat-q-batch",
            items=[
                BatchVerifyItem(
                    kind="linear",
                    request=LinearVerifyRequest(
                        request_id=f"flat-q-req-{index}",
                        proposal_id=f"flat-q-p{index}",
                        prefix_ids=[1],
                        draft_tokens=[index],
                        allow_bonus=False,
                        decoding={"mode": "sampling", "seed": 5},
                        metadata={
                            "draft_distribution_format": "sparse_flat_v1",
                            "draft_distribution_vocab_size": 2,
                            "draft_distribution_step_lengths": [2],
                            "draft_distribution_flat_indices": [0, 1],
                            "draft_distribution_flat_values": [0.5, 0.5],
                            "draft_sample_trace": [{"step": 0, "token_id": index}],
                        },
                    ),
                )
                for index in range(2)
            ],
        )

        body = encode_batch_request_binary_q(batch_request)
        self.assertIsInstance(body, bytes)
        decoded = decode_batch_request_binary_q(body)

        self.assertEqual(decoded.batch_id, "flat-q-batch")
        self.assertEqual(len(decoded.items), 2)
        for item in decoded.items:
            metadata = dict(item.request.metadata)
            self.assertEqual(metadata["draft_distribution_format"], "sparse_binary_v1")
            self.assertEqual(metadata["draft_distribution_original_format"], "sparse_flat_v1")
            self.assertNotIn("draft_distribution_flat_indices", metadata)
            self.assertEqual(metadata["draft_sample_trace"][0]["step"], 0)
            binary_flat = decode_sparse_binary_distribution_flat(metadata)
            self.assertIsNotNone(binary_flat)
            assert binary_flat is not None
            lengths, flat_indices, flat_values = binary_flat
            self.assertEqual(lengths, [2])
            self.assertEqual(list(flat_indices), [0, 1])
            self.assertEqual([round(float(value), 6) for value in flat_values], [0.5, 0.5])

    def test_sparse_flat_q_binary_codec_preserves_unencoded_batch_items(self) -> None:
        batch_request = BatchVerifyRequest(
            batch_id="mixed-q-batch",
            items=[
                BatchVerifyItem(
                    kind="linear",
                    request=LinearVerifyRequest(
                        request_id="plain-req",
                        proposal_id="plain-p",
                        prefix_ids=[1],
                        draft_tokens=[0],
                        allow_bonus=False,
                        metadata={"plain_metadata": True},
                    ),
                ),
                BatchVerifyItem(
                    kind="linear",
                    request=LinearVerifyRequest(
                        request_id="flat-q-req",
                        proposal_id="flat-q-p",
                        prefix_ids=[1],
                        draft_tokens=[1],
                        allow_bonus=False,
                        decoding={"mode": "sampling", "seed": 5},
                        metadata={
                            "draft_distribution_format": "sparse_flat_v1",
                            "draft_distribution_vocab_size": 2,
                            "draft_distribution_step_lengths": [2],
                            "draft_distribution_flat_indices": [0, 1],
                            "draft_distribution_flat_values": [0.5, 0.5],
                        },
                    ),
                ),
            ],
        )

        body = encode_batch_request_binary_q(batch_request)
        self.assertIsInstance(body, bytes)
        decoded = decode_batch_request_binary_q(body)

        self.assertTrue(decoded.items[0].request.metadata["plain_metadata"])
        self.assertNotIn("draft_distribution_format", decoded.items[0].request.metadata)
        encoded_metadata = decoded.items[1].request.metadata
        self.assertEqual(encoded_metadata["draft_distribution_format"], "sparse_binary_v1")
        binary_flat = decode_sparse_binary_distribution_flat(encoded_metadata)
        self.assertIsNotNone(binary_flat)
        assert binary_flat is not None
        lengths, flat_indices, flat_values = binary_flat
        self.assertEqual(lengths, [2])
        self.assertEqual(list(flat_indices), [0, 1])
        self.assertEqual([round(float(value), 6) for value in flat_values], [0.5, 0.5])

    def test_verify_request_transport_uses_binary_sparse_q_for_linear_request(self) -> None:
        request = LinearVerifyRequest(
            request_id="transport-linear-req",
            proposal_id="transport-linear-p0",
            prefix_ids=[1],
            draft_tokens=[0],
            allow_bonus=False,
            decoding={"mode": "sampling", "seed": 5},
            metadata={
                "draft_distribution_format": "sparse_nonzero",
                "draft_distribution_vocab_size": 2,
                "draft_token_distribution_indices": [[0, 1]],
                "draft_token_distribution_values": [[0.5, 0.5]],
            },
        )

        encoded = VerifyRequestTransport().encode_linear(request)
        decoded = decode_linear_request_binary_q(encoded.body)

        self.assertEqual(encoded.content_type, BINARY_Q_CONTENT_TYPE)
        self.assertTrue(encoded.binary_q_transport)
        self.assertNotIn(b"draft_token_distribution_indices", encoded.body)
        self.assertEqual(decoded.request_id, "transport-linear-req")
        self.assertEqual(decoded.metadata["draft_distribution_format"], "sparse_binary_v1")

    def test_verify_request_transport_falls_back_to_json_without_sparse_q(self) -> None:
        request = LinearVerifyRequest(
            request_id="transport-json-req",
            proposal_id="transport-json-p0",
            prefix_ids=[1],
            draft_tokens=[0],
            allow_bonus=False,
            metadata={"target_session_run_id": "json-run"},
        )

        encoded = VerifyRequestTransport().encode_linear(request)
        payload = json.loads(encoded.body.decode("utf-8"))

        self.assertEqual(encoded.content_type, JSON_CONTENT_TYPE)
        self.assertFalse(encoded.binary_q_transport)
        self.assertEqual(payload["request_id"], "transport-json-req")
        self.assertEqual(payload["metadata"]["target_session_run_id"], "json-run")

    def test_verify_request_transport_uses_binary_sparse_q_for_batch_request(self) -> None:
        batch_request = BatchVerifyRequest(
            batch_id="transport-batch",
            items=[
                BatchVerifyItem(
                    kind="linear",
                    request=LinearVerifyRequest(
                        request_id=f"transport-batch-req-{index}",
                        proposal_id=f"transport-batch-p{index}",
                        prefix_ids=[1],
                        draft_tokens=[index],
                        allow_bonus=False,
                        decoding={"mode": "sampling", "seed": 5 + index},
                        metadata={
                            "draft_distribution_format": "sparse_flat_v1",
                            "draft_distribution_vocab_size": 2,
                            "draft_distribution_step_lengths": [2],
                            "draft_distribution_flat_indices": [0, 1],
                            "draft_distribution_flat_values": [0.5, 0.5],
                        },
                    ),
                )
                for index in range(2)
            ],
        )

        encoded = VerifyRequestTransport().encode_batch(batch_request)
        decoded = decode_batch_request_binary_q(encoded.body)

        self.assertEqual(encoded.content_type, BINARY_Q_CONTENT_TYPE)
        self.assertTrue(encoded.binary_q_transport)
        self.assertNotIn(b"draft_distribution_flat_indices", encoded.body)
        self.assertEqual(decoded.batch_id, "transport-batch")
        for item in decoded.items:
            self.assertEqual(item.request.metadata["draft_distribution_format"], "sparse_binary_v1")

    def test_http_linear_client_sends_sparse_q_binary_body(self) -> None:
        captured: dict[str, Any] = {}

        class TargetModel:
            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                del prefix_ids
                return [-math.inf, 10.0]

        verifier = SamplingLinearVerifier(model=TargetModel())

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                content_length = int(self.headers["Content-Length"])
                raw = self.rfile.read(content_length)
                captured["content_type"] = self.headers.get("Content-Type")
                captured["raw_body"] = raw
                request = decode_linear_request_binary_q(raw)
                captured["metadata"] = dict(request.metadata)
                response = verifier.verify_request(request)
                body = json.dumps(response.to_dict()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return None

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(_shutdown_server, server, thread)

        proposal = CandidateProposal(
            proposal_id="binary-q-p0",
            request_id="binary-q-req",
            worker_id="draft",
            shape="linear",
            tokens=[0],
            metadata={
                "prefix_ids": [1],
                "allow_bonus": False,
                "decoding": {"mode": "sampling", "seed": 5},
                "target_session_run_id": "run-compact",
                "linear_verify_backend": "session_block",
                "draft_distribution_format": "sparse_nonzero",
                "draft_distribution_vocab_size": 2,
                "draft_token_distribution_indices": [[0, 1]],
                "draft_token_distribution_values": [[0.5, 0.5]],
                "draft_sample_trace": [{"step": 0, "token_id": 0}],
                "draft_token_forward_events": [{"duration_ms": 1.0}],
                "draft_cache_forward_events": [{"duration_ms": 2.0}],
                "backend_capabilities": {"graph_sample": True},
                "device": "cuda:0",
            },
        )
        client = HttpLinearVerifierClient(base_url=f"http://127.0.0.1:{server.server_port}")
        result = client.verify_proposal(proposal)

        self.assertEqual(captured["content_type"], BINARY_Q_CONTENT_TYPE)
        self.assertNotIn(b"draft_token_distribution_indices", captured["raw_body"])
        self.assertNotIn(b"draft_sample_trace", captured["raw_body"])
        self.assertNotIn(b"draft_token_forward_events", captured["raw_body"])
        self.assertNotIn(b"backend_capabilities", captured["raw_body"])
        self.assertEqual(captured["metadata"]["draft_distribution_format"], "sparse_binary_v1")
        self.assertEqual(captured["metadata"]["target_session_run_id"], "run-compact")
        self.assertEqual(captured["metadata"]["linear_verify_backend"], "session_block")
        self.assertNotIn("prefix_ids", captured["metadata"])
        self.assertNotIn("draft_sample_trace", captured["metadata"])
        self.assertNotIn("draft_token_forward_events", captured["metadata"])
        self.assertNotIn("backend_capabilities", captured["metadata"])
        self.assertTrue(captured["metadata"]["linear_verify_transport_metadata_compacted"])
        self.assertGreater(
            captured["metadata"]["linear_verify_transport_original_key_count"],
            captured["metadata"]["linear_verify_transport_key_count"],
        )
        self.assertEqual(result.correction_token, 1)
        self.assertTrue(result.payload["linear_response_payload_compacted"])
        self.assertEqual(result.payload["correction_token"], 1)
        self.assertNotIn("metadata", result.payload)
        self.assertNotIn("timing", result.payload)
        self.assertIn("sampling_trace", result.payload["linear_response_payload_metadata_keys"])
        self.assertTrue(result.metadata["linear_result_metadata_timing_compacted"])
        self.assertIn("client_events", result.metadata["linear_result_timing_keys"])
        self.assertNotIn("timing", result.metadata)
        self.assertIn("client_events", result.timing)
        self.assertTrue(
            result.timing["client_events"][1]["metadata"]["binary_q_transport"]
        )

    def test_http_linear_batch_client_compacts_sparse_q_binary_metadata(self) -> None:
        captured: dict[str, Any] = {}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                content_length = int(self.headers["Content-Length"])
                raw = self.rfile.read(content_length)
                captured["content_type"] = self.headers.get("Content-Type")
                captured["raw_body"] = raw
                batch_request = decode_batch_request_binary_q(raw)
                captured["metadata_by_request"] = [
                    dict(item.request.metadata)
                    for item in batch_request.items
                ]
                response = BatchVerifyResponse(
                    batch_id=batch_request.batch_id,
                    results=[
                        BatchVerifyResultItem(
                            kind="linear",
                            response=LinearVerifyResponse(
                                request_id=item.request.request_id,
                                proposal_id=item.request.proposal_id,
                                accepted_prefix_len=0,
                                verified_tokens=[],
                                correction_token=1,
                                metadata={"server_seen": item.request.proposal_id},
                            ),
                        )
                        for item in batch_request.items
                    ],
                    timing={"server_batch_total_ms": 0.1},
                )
                body = json.dumps(response.to_dict()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                return None

        server = HTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(_shutdown_server, server, thread)

        proposals = [
            CandidateProposal(
                proposal_id=f"binary-q-batch-p{index}",
                request_id=f"binary-q-batch-req-{index}",
                worker_id="draft",
                shape="linear",
                tokens=[0],
                metadata={
                    "prefix_ids": [1],
                    "allow_bonus": False,
                    "decoding": {"mode": "sampling", "seed": 5 + index},
                    "target_session_run_id": "run-batch-compact",
                    "sampling_target_verify_backend": "qwen3_graph_session",
                    "draft_distribution_format": "sparse_flat_v1",
                    "draft_distribution_vocab_size": 2,
                    "draft_distribution_step_lengths": [2],
                    "draft_distribution_flat_indices": [0, 1],
                    "draft_distribution_flat_values": [0.5, 0.5],
                    "draft_sample_trace": [{"step": 0, "token_id": index}],
                    "draft_token_forward_events": [{"duration_ms": 1.0}],
                    "backend_capabilities": {"graph_sample": True},
                    "runner_id": "draft",
                },
            )
            for index in range(2)
        ]
        client = HttpLinearVerifierClient(base_url=f"http://127.0.0.1:{server.server_port}")
        results = client.verify_batch(proposals)

        self.assertEqual(captured["content_type"], BINARY_Q_CONTENT_TYPE)
        self.assertNotIn(b"draft_distribution_flat_indices", captured["raw_body"])
        self.assertNotIn(b"draft_sample_trace", captured["raw_body"])
        self.assertNotIn(b"draft_token_forward_events", captured["raw_body"])
        self.assertNotIn(b"backend_capabilities", captured["raw_body"])
        self.assertEqual([result.correction_token for result in results], [1, 1])
        self.assertTrue(all(result.payload["linear_response_payload_compacted"] for result in results))
        self.assertTrue(all(result.payload["correction_token"] == 1 for result in results))
        self.assertTrue(all("metadata" not in result.payload for result in results))
        self.assertTrue(all("timing" not in result.payload for result in results))
        self.assertTrue(all(result.metadata["linear_result_metadata_timing_compacted"] for result in results))
        self.assertTrue(all("client_events" in result.metadata["linear_result_timing_keys"] for result in results))
        self.assertTrue(all("timing" not in result.metadata for result in results))
        self.assertTrue(all("client_events" in result.timing for result in results))
        self.assertIn("verify.http_total", [event["phase"] for event in results[0].timing["client_events"]])
        self.assertEqual(
            [event["phase"] for event in results[1].timing["client_events"]],
            ["verify.response_validate"],
        )
        self.assertTrue(results[1].timing["batch_client_events_compacted"])
        self.assertEqual(results[1].timing["batch_client_event_count"], 3)
        self.assertEqual(len(captured["metadata_by_request"]), 2)
        for metadata in captured["metadata_by_request"]:
            self.assertEqual(metadata["draft_distribution_format"], "sparse_binary_v1")
            self.assertEqual(metadata["draft_distribution_original_format"], "sparse_flat_v1")
            self.assertEqual(metadata["target_session_run_id"], "run-batch-compact")
            self.assertEqual(
                metadata["sampling_target_verify_backend"],
                "qwen3_graph_session",
            )
            self.assertNotIn("prefix_ids", metadata)
            self.assertNotIn("draft_sample_trace", metadata)
            self.assertNotIn("draft_token_forward_events", metadata)
            self.assertNotIn("backend_capabilities", metadata)
            self.assertTrue(metadata["linear_verify_transport_metadata_compacted"])
            self.assertGreater(
                metadata["linear_verify_transport_original_key_count"],
                metadata["linear_verify_transport_key_count"],
            )

    def test_a100_linear_handler_uses_single_pass_response_serialization(self) -> None:
        class FakeGreedyVerifier:
            backend_name = "greedy"

            def verify_request(self, request: LinearVerifyRequest) -> LinearVerifyResponse:
                del request
                raise AssertionError("sampling request should not route to greedy verifier")

        class FakeSamplingVerifier:
            backend_name = "sampling"

            def verify_request(self, request: LinearVerifyRequest) -> LinearVerifyResponse:
                return LinearVerifyResponse(
                    request_id=request.request_id,
                    proposal_id=request.proposal_id,
                    accepted_prefix_len=0,
                    verified_tokens=[],
                    correction_token=1,
                    metadata={"sampling_verifier": True, "sampling_correction": True},
                    timing={"target_forward_total_ms": 0.2},
                )

        components = self.service.TargetVerifyComponents(
            greedy_linear_verifier=FakeGreedyVerifier(),
            sampling_linear_verifier=FakeSamplingVerifier(),
            tree_verifier=SimpleNamespace(backend_name="tree"),
        )
        handler = self.service.make_handler(components)
        server = HTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(_shutdown_server, server, thread)

        proposal = CandidateProposal(
            proposal_id="single-pass-linear-p0",
            request_id="single-pass-linear-req",
            worker_id="draft",
            shape="linear",
            tokens=[0],
            metadata={
                "prefix_ids": [1],
                "allow_bonus": False,
                "decoding": {"mode": "sampling", "seed": 5},
                "draft_distribution_format": "sparse_nonzero",
                "draft_distribution_vocab_size": 2,
                "draft_token_distribution_indices": [[0, 1]],
                "draft_token_distribution_values": [[0.5, 0.5]],
            },
        )
        client = HttpLinearVerifierClient(base_url=f"http://127.0.0.1:{server.server_port}")
        result = client.verify_proposal(proposal)

        response_timing = result.timing["response_timing"]
        self.assertEqual(result.correction_token, 1)
        self.assertTrue(response_timing["response_serialize_single_pass"])
        self.assertNotIn("response_serialize_ms", response_timing)
        self.assertIn("server_total_ms", response_timing)

    def test_a100_linear_batch_handler_uses_single_pass_response_serialization(self) -> None:
        class FakeGreedyVerifier:
            backend_name = "greedy"

            def verify_requests_batch(
                self,
                requests: list[LinearVerifyRequest],
                *,
                batch_id: str | None = None,
            ) -> list[LinearVerifyResponse]:
                del requests, batch_id
                raise AssertionError("sampling batch should not route to greedy verifier")

        class FakeSamplingVerifier:
            backend_name = "sampling"

            def verify_requests_batch(
                self,
                requests: list[LinearVerifyRequest],
                *,
                batch_id: str | None = None,
            ) -> list[LinearVerifyResponse]:
                del batch_id
                return [
                    LinearVerifyResponse(
                        request_id=request.request_id,
                        proposal_id=request.proposal_id,
                        accepted_prefix_len=0,
                        verified_tokens=[],
                        correction_token=1,
                        metadata={"sampling_verifier": True, "sampling_correction": True},
                        timing={"target_forward_total_ms": 0.2},
                    )
                    for request in requests
                ]

        components = self.service.TargetVerifyComponents(
            greedy_linear_verifier=FakeGreedyVerifier(),
            sampling_linear_verifier=FakeSamplingVerifier(),
            tree_verifier=SimpleNamespace(backend_name="tree"),
        )
        handler = self.service.make_handler(components)
        server = HTTPServer(("127.0.0.1", 0), handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(_shutdown_server, server, thread)

        proposals = [
            CandidateProposal(
                proposal_id=f"single-pass-batch-p{index}",
                request_id=f"single-pass-batch-req-{index}",
                worker_id="draft",
                shape="linear",
                tokens=[0],
                metadata={
                    "prefix_ids": [1],
                    "allow_bonus": False,
                    "decoding": {"mode": "sampling", "seed": 5 + index},
                    "draft_distribution_format": "sparse_flat_v1",
                    "draft_distribution_vocab_size": 2,
                    "draft_distribution_step_lengths": [2],
                    "draft_distribution_flat_indices": [0, 1],
                    "draft_distribution_flat_values": [0.5, 0.5],
                },
            )
            for index in range(2)
        ]
        client = HttpLinearVerifierClient(base_url=f"http://127.0.0.1:{server.server_port}")
        results = client.verify_batch(proposals)

        self.assertEqual([result.correction_token for result in results], [1, 1])
        for result in results:
            response_timing = result.timing["response_timing"]
            self.assertTrue(response_timing["response_serialize_single_pass"])
            self.assertNotIn("response_serialize_ms", response_timing)
            self.assertIn("server_batch_total_ms", response_timing)

    def test_target_verify_components_route_sampling_and_greedy_linear_requests(self) -> None:
        class FakeGreedyVerifier:
            def __init__(self) -> None:
                self.batch_calls: list[dict[str, Any]] = []
                self.single_calls: list[str] = []

            def verify_request(self, request: LinearVerifyRequest) -> object:
                self.single_calls.append(request.request_id)
                return SimpleNamespace(kind="greedy-single", request_id=request.request_id)

            def verify_requests_batch(
                self,
                requests: list[LinearVerifyRequest],
                *,
                batch_id: str | None = None,
            ) -> list[object]:
                self.batch_calls.append({"batch_id": batch_id, "request_count": len(requests)})
                return [
                    SimpleNamespace(kind="greedy-batch", request_id=request.request_id)
                    for request in requests
                ]

        class FakeSamplingVerifier:
            def __init__(self) -> None:
                self.single_calls: list[str] = []

            def verify_request(self, request: LinearVerifyRequest) -> object:
                self.single_calls.append(request.request_id)
                return SimpleNamespace(kind="sampling-single", request_id=request.request_id)

        greedy = FakeGreedyVerifier()
        sampling = FakeSamplingVerifier()
        components = self.service.TargetVerifyComponents(
            greedy_linear_verifier=greedy,
            sampling_linear_verifier=sampling,
            tree_verifier=SimpleNamespace(),
        )
        greedy_request = LinearVerifyRequest(
            request_id="greedy",
            proposal_id="p-greedy",
            prefix_ids=[1],
            draft_tokens=[2],
            decoding={"mode": "greedy"},
        )
        sampling_request = LinearVerifyRequest(
            request_id="sampling",
            proposal_id="p-sampling",
            prefix_ids=[1],
            draft_tokens=[2],
            decoding={"mode": "sampling"},
        )

        greedy_responses = components.verify_linear_requests([greedy_request], batch_id="batch-g")
        mixed_responses = components.verify_linear_requests(
            [greedy_request, sampling_request],
            batch_id="batch-mixed",
        )

        self.assertEqual(greedy_responses[0].kind, "greedy-batch")
        self.assertEqual(greedy.batch_calls, [{"batch_id": "batch-g", "request_count": 1}])
        self.assertEqual([response.kind for response in mixed_responses], ["greedy-single", "sampling-single"])
        self.assertEqual(greedy.single_calls, ["greedy"])
        self.assertEqual(sampling.single_calls, ["sampling"])

    def test_sampling_linear_verifier_returns_correction_metadata(self) -> None:
        class TargetModel:
            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                return [-math.inf, 10.0]

        verifier = SamplingLinearVerifier(model=TargetModel())
        response = verifier.verify_request(
            LinearVerifyRequest(
                request_id="req-1",
                proposal_id="p1",
                prefix_ids=[1],
                draft_tokens=[0],
                decoding={"mode": "sampling", "seed": 5},
                metadata={"draft_token_distributions": [[0.5, 0.5]]},
            )
        )

        self.assertEqual(response.accepted_prefix_len, 0)
        self.assertEqual(response.correction_token, 1)
        self.assertIsNone(response.bonus_token)
        self.assertTrue(response.metadata["sampling_correction"])
        self.assertFalse(response.metadata["single_run_token_match_required"])
        self.assertTrue(response.metadata["fixed_seed_reproducible"])
        trace = response.metadata["sampling_trace"][0]
        self.assertEqual(trace["draft_token"], 0)
        self.assertEqual(trace["target_prob"], 0.0)
        self.assertAlmostEqual(trace["draft_prob"], 0.5)
        self.assertEqual(trace["accept_probability"], 0.0)

    def test_sampling_linear_verifier_accepts_sparse_draft_distribution_metadata(self) -> None:
        class TargetModel:
            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                del prefix_ids
                return [-math.inf, 10.0]

        verifier = SamplingLinearVerifier(model=TargetModel())
        response = verifier.verify_request(
            LinearVerifyRequest(
                request_id="req-sparse-q",
                proposal_id="p-sparse-q",
                prefix_ids=[1],
                draft_tokens=[0],
                decoding={"mode": "sampling", "seed": 5},
                metadata={
                    "draft_distribution_format": "sparse_nonzero",
                    "draft_distribution_vocab_size": 2,
                    "draft_token_distribution_indices": [[0, 1]],
                    "draft_token_distribution_values": [[0.5, 0.5]],
                },
            )
        )

        self.assertEqual(response.accepted_prefix_len, 0)
        self.assertEqual(response.correction_token, 1)
        trace = response.metadata["sampling_trace"][0]
        self.assertEqual(trace["target_prob"], 0.0)
        self.assertAlmostEqual(trace["draft_prob"], 0.5)
        self.assertEqual(trace["accept_probability"], 0.0)

    def test_sampling_linear_verifier_uses_parallel_full_forward(self) -> None:
        class TargetModel:
            def __init__(self) -> None:
                self.forward_inputs: list[list[int]] = []

            def forward(self, request: Any) -> Any:
                self.forward_inputs.append(list(request.input_ids))
                return SimpleNamespace(
                    logits=[
                        [-100.0, -100.0, -100.0],
                        [100.0, -100.0, -100.0],
                        [-100.0, 100.0, -100.0],
                        [-100.0, -100.0, 100.0],
                    ],
                    metadata={"runner_id": "parallel-target"},
                    timing_ms=0.7,
                )

            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                del prefix_ids
                raise AssertionError("parallel sampling verify must not call next_token_logits")

        model = TargetModel()
        verifier = SamplingLinearVerifier(model=model)
        response = verifier.verify_request(
            LinearVerifyRequest(
                request_id="req-parallel",
                proposal_id="p-parallel",
                prefix_ids=[10, 11],
                draft_tokens=[0, 1],
                decoding={"mode": "sampling", "seed": 7},
                metadata={
                    "draft_token_distributions": [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                    ]
                },
            )
        )

        self.assertEqual(model.forward_inputs, [[10, 11, 0, 1]])
        self.assertEqual(response.accepted_prefix_len, 2)
        self.assertEqual(response.verified_tokens, [0, 1])
        self.assertIsNone(response.correction_token)
        self.assertEqual(response.bonus_token, 2)
        self.assertEqual(response.metadata["sampling_target_verify_backend"], "parallel_full_forward")
        self.assertTrue(response.metadata["sampling_parallel_target_forward"])
        self.assertEqual(response.metadata["target_forward_call_count"], 1)
        self.assertEqual(response.metadata["sampling_bonus_token"], 2)
        self.assertEqual(response.metadata["target_forward_model_metadata"]["runner_id"], "parallel-target")

    def test_sampling_linear_verifier_uses_target_session_hook_and_commits(self) -> None:
        commits: list[dict[str, Any]] = []

        class TargetModel:
            def sampling_target_session_logits(self, **kwargs: Any) -> dict[str, Any]:
                self.kwargs = dict(kwargs)

                def commit(**commit_kwargs: Any) -> dict[str, Any]:
                    commits.append(dict(commit_kwargs))
                    return {
                        "target_session_cache_commit": True,
                        "target_session_cache_commit_kind": "append_one",
                    }

                return {
                    "step_logits": [
                        [100.0, -100.0, -100.0],
                        [-100.0, 100.0, -100.0],
                    ],
                    "bonus_logits": [-100.0, -100.0, 100.0],
                    "commit": commit,
                    "metadata": {
                        "sampling_target_verify_backend": "target_session_fake",
                        "target_session_cache_reused": True,
                    },
                }

            def forward(self, request: Any) -> Any:
                del request
                raise AssertionError("sampling target session hook should avoid full forward")

        verifier = SamplingLinearVerifier(model=TargetModel())
        response = verifier.verify_request(
            LinearVerifyRequest(
                request_id="req-session",
                proposal_id="p-session",
                prefix_ids=[10, 11],
                draft_tokens=[0, 1],
                decoding={"mode": "sampling", "seed": 7},
                metadata={
                    "draft_token_distributions": [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                    ],
                    "sampling_target_verify_backend": "target_session",
                },
            )
        )

        self.assertEqual(response.accepted_prefix_len, 2)
        self.assertEqual(response.bonus_token, 2)
        self.assertEqual(response.metadata["sampling_target_verify_backend"], "target_session_fake")
        self.assertTrue(response.metadata["sampling_target_session_verify"])
        self.assertTrue(response.metadata["sampling_target_session_commit"])
        self.assertEqual(response.metadata["target_session_cache_commit_kind"], "append_one")
        self.assertEqual(
            commits,
            [
                {
                    "accepted_tokens": [0, 1],
                    "correction_token": None,
                    "bonus_token": 2,
                    "stop_reason": "all_accepted_bonus_sampled",
                }
            ],
        )

    def test_sampling_linear_verifier_uses_target_session_batch_hook(self) -> None:
        commits: list[dict[str, Any]] = []

        class TargetModel:
            def sampling_target_session_logits_batch(
                self,
                requests: list[dict[str, Any]],
                *,
                batch_id: str | None = None,
            ) -> list[dict[str, Any]]:
                self.requests = list(requests)
                self.batch_id = batch_id

                def commit_for(index: int):
                    def commit(**commit_kwargs: Any) -> dict[str, Any]:
                        commits.append({"index": index, **dict(commit_kwargs)})
                        return {
                            "target_session_cache_commit": True,
                            "target_session_cache_commit_kind": "append_one",
                        }

                    return commit

                return [
                    {
                        "step_logits": [[100.0, -100.0, -100.0]],
                        "bonus_logits": [-100.0, 100.0, -100.0],
                        "commit": commit_for(0),
                        "metadata": {
                            "sampling_target_verify_backend": "target_session_batch_fake",
                            "batch_index": 0,
                            "shared_forward_id": "fake-batch",
                        },
                    },
                    {
                        "step_logits": [[-100.0, 100.0, -100.0]],
                        "bonus_logits": [-100.0, -100.0, 100.0],
                        "commit": commit_for(1),
                        "metadata": {
                            "sampling_target_verify_backend": "target_session_batch_fake",
                            "batch_index": 1,
                            "shared_forward_id": "fake-batch",
                        },
                    },
                ]

            def sampling_target_session_logits(self, **kwargs: Any) -> dict[str, Any]:
                del kwargs
                raise AssertionError("batch sampling verify should not call the single hook")

            def forward(self, request: Any) -> Any:
                del request
                raise AssertionError("batch sampling verify should avoid full forward")

        verifier = SamplingLinearVerifier(model=TargetModel())
        responses = verifier.verify_requests_batch(
            [
                LinearVerifyRequest(
                    request_id="req-a",
                    proposal_id="p-a",
                    prefix_ids=[10, 11],
                    draft_tokens=[0],
                    decoding={"mode": "sampling", "seed": 7},
                    metadata={
                        "draft_token_distributions": [[1.0, 0.0, 0.0]],
                        "sampling_target_verify_backend": "target_session",
                    },
                ),
                LinearVerifyRequest(
                    request_id="req-b",
                    proposal_id="p-b",
                    prefix_ids=[20, 21],
                    draft_tokens=[1],
                    decoding={"mode": "sampling", "seed": 7},
                    metadata={
                        "draft_token_distributions": [[0.0, 1.0, 0.0]],
                        "sampling_target_verify_backend": "target_session",
                    },
                ),
            ],
            batch_id="sampling-batch",
        )

        self.assertEqual([response.bonus_token for response in responses], [1, 2])
        self.assertTrue(all(response.metadata["sampling_target_session_batch_verify"] for response in responses))
        self.assertEqual(
            [response.metadata["sampling_target_verify_backend"] for response in responses],
            ["target_session_batch_fake", "target_session_batch_fake"],
        )
        self.assertEqual(
            commits,
            [
                {
                    "index": 0,
                    "accepted_tokens": [0],
                    "correction_token": None,
                    "bonus_token": 1,
                    "stop_reason": "all_accepted_bonus_sampled",
                },
                {
                    "index": 1,
                    "accepted_tokens": [1],
                    "correction_token": None,
                    "bonus_token": 2,
                    "stop_reason": "all_accepted_bonus_sampled",
                },
            ],
        )

    def test_sampling_linear_verifier_prefers_tensor_native_batch_verify_hook(self) -> None:
        class TargetModel:
            def sampling_target_session_verify_batch(
                self,
                requests: list[dict[str, Any]],
                *,
                batch_id: str | None = None,
            ) -> list[dict[str, Any]]:
                self.requests = list(requests)
                self.batch_id = batch_id
                return [
                    {
                        "request_id": "req-a",
                        "proposal_id": "p-a",
                        "accepted_prefix_len": 1,
                        "verified_tokens": [0],
                        "correction_token": None,
                        "bonus_token": 2,
                        "decoding": {"mode": "sampling", "seed": 7, "temperature": 1.0, "top_p": 1.0, "top_k": None},
                        "metadata": {
                            "sampling_verifier": True,
                            "sampling_target_session_batch_verify": True,
                            "sampling_target_tensor_native_verify": True,
                        },
                        "timing": {},
                    }
                ]

            def sampling_target_session_logits_batch(self, **kwargs: Any) -> list[dict[str, Any]]:
                del kwargs
                raise AssertionError("tensor-native verify hook should be preferred over logits batch hook")

        verifier = SamplingLinearVerifier(model=TargetModel())
        responses = verifier.verify_requests_batch(
            [
                LinearVerifyRequest(
                    request_id="req-a",
                    proposal_id="p-a",
                    prefix_ids=[10, 11],
                    draft_tokens=[0],
                    decoding={"mode": "sampling", "seed": 7},
                    metadata={
                        "draft_distribution_format": "sparse_nonzero",
                        "draft_distribution_vocab_size": 3,
                        "draft_token_distribution_indices": [[0]],
                        "draft_token_distribution_values": [[1.0]],
                        "sampling_target_verify_backend": "target_session",
                    },
                ),
            ],
            batch_id="native-batch",
        )

        self.assertEqual(responses[0].bonus_token, 2)
        self.assertTrue(responses[0].metadata["sampling_target_tensor_native_verify"])

    def test_sampling_linear_verifier_accepts_path_offset_logits(self) -> None:
        class TargetModel:
            def __init__(self) -> None:
                self.forward_metadata: list[dict[str, Any]] = []

            def forward(self, request: Any) -> Any:
                self.forward_metadata.append(dict(request.metadata))
                return SimpleNamespace(
                    logits=[
                        [100.0, -100.0, -100.0],
                        [-100.0, 100.0, -100.0],
                        [-100.0, -100.0, 100.0],
                    ],
                    metadata={
                        "runner_id": "path-offset-target",
                        "logit_position_offset": 2,
                    },
                    timing_ms=0.5,
                )

            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                del prefix_ids
                raise AssertionError("path-offset sampling verify must not call next_token_logits")

        model = TargetModel()
        verifier = SamplingLinearVerifier(model=model)
        response = verifier.verify_request(
            LinearVerifyRequest(
                request_id="req-path-offset",
                proposal_id="p-path-offset",
                prefix_ids=[10, 11, 12],
                draft_tokens=[0, 1],
                decoding={"mode": "sampling", "seed": 7},
                metadata={
                    "draft_token_distributions": [
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                    ]
                },
            )
        )

        self.assertEqual(model.forward_metadata[0]["prefix_ids"], [10, 11, 12])
        self.assertEqual(model.forward_metadata[0]["draft_tokens"], [0, 1])
        self.assertEqual(response.accepted_prefix_len, 2)
        self.assertEqual(response.verified_tokens, [0, 1])
        self.assertEqual(response.bonus_token, 2)
        self.assertEqual(response.metadata["sampling_target_forward_logit_position_offset"], 2)


def _shutdown_server(server: HTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    thread.join(timeout=2)
    server.server_close()


if __name__ == "__main__":
    unittest.main()
