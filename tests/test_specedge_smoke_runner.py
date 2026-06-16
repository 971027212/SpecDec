"""Four-method smoke runner helper tests."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace

from specplatform.core import CandidateProposal, VerificationResult
from specplatform.draft import DraftGeneration, GreedyDraftRunner
from specplatform.verification import LinearVerifyRequest, SamplingLinearVerifier


def _load_runner_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "3090_specedge_smoke.py"
    spec = importlib.util.spec_from_file_location("specedge_smoke_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load 3090_specedge_smoke.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


class FourMethodSmokeRunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runner = _load_runner_module()

    def test_public_methods_include_three_optimized_methods(self) -> None:
        self.runner._validate_public_methods(
            ["target_only", "specedge_pipeline", "sled_async", "dip_sd", "classic_spec"]
        )
        with self.assertRaisesRegex(ValueError, "linear.*tree_stop_wait.*public method"):
            self.runner._validate_public_methods(["linear", "tree_stop_wait"])

    def test_default_methods_are_public_method_surface(self) -> None:
        settings = self.runner._settings(SimpleNamespace(**_empty_args()), {})
        self.assertEqual(settings["methods"], list(self.runner.FOUR_METHODS))
        self.assertNotIn("classic_spec", settings["methods"])

    def test_method_registry_describes_classic_spec_components(self) -> None:
        recipe = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe("classic_spec")

        self.assertEqual(recipe.runtime, "sync")
        self.assertEqual(recipe.draft_strategy, "classic_spec_sample")
        self.assertEqual(recipe.verify_strategy, "linear_batch")
        self.assertEqual(recipe.scheduler_strategy, "round_robin")
        self.assertEqual(recipe.acceptance_policy, "sampling_prefix")
        self.assertEqual(recipe.warmup_draft_types, ("greedy",))
        self.assertIn("standard_verify_request_builder", recipe.platform_capabilities)
        self.assertIn("sparse_q_binary_transport", recipe.platform_capabilities)
        self.assertIn("tensor_native_sampling_verify", recipe.platform_capabilities)
        self.assertIn("multi_request_batch_verify", recipe.platform_capabilities)
        self.assertIn(
            "classic_spec",
            self.runner.DEFAULT_METHOD_REGISTRY.method_names_with_platform_capability(
                "target_only_sampling_baseline"
            ),
        )
        self.assertIn(
            "classic_spec",
            self.runner.DEFAULT_METHOD_REGISTRY.config_prefixes_with_platform_capability(
                "target_only_sampling_baseline"
            ),
        )
        self.assertFalse(recipe.is_default)
        self.assertIn("classic_spec", self.runner.PUBLIC_METHODS)

    def test_public_speculative_recipes_declare_shared_verify_platform_capabilities(self) -> None:
        for method in ("specedge_pipeline", "sled_async", "dip_sd", "classic_spec"):
            recipe = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe(method)
            self.assertIn("standard_verify_request_builder", recipe.platform_capabilities)
            self.assertIn("multi_request_batch_verify", recipe.platform_capabilities)
            self.assertIn("compact_verify_payloads", recipe.platform_capabilities)
            self.assertIn("typed_array_low_copy_payload", recipe.platform_capabilities)

    def test_linear_speculative_recipes_declare_lazy_reject_capability(self) -> None:
        for method in ("sled_async", "dip_sd", "classic_spec"):
            recipe = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe(method)
            self.assertIn("linear_lazy_reject_early_stop", recipe.platform_capabilities)
        specedge = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe("specedge_pipeline")
        self.assertNotIn("linear_lazy_reject_early_stop", specedge.platform_capabilities)

    def test_classic_spec_recipe_runs_linear_runtime_components(self) -> None:
        class FakeDraftModel:
            max_len = 32
            runner_id = "classic-draft"

            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                self.prefix_ids = list(prefix_ids)
                return [0.0, 2.0, 1.0, -1.0]

        class FakeDraftRunner:
            runner_id = "classic-draft"

            def __init__(self) -> None:
                self.model = FakeDraftModel()

        class FakeVerifier:
            def verify_batch(
                self,
                proposals: list[object],
                context: object | None = None,
            ) -> list[VerificationResult]:
                self.proposals = list(proposals)
                self.context = context
                return [
                    VerificationResult(
                        request_id=proposal.request_id,
                        proposal_id=proposal.proposal_id,
                        shape=proposal.shape,
                        accepted_prefix_len=1,
                        verified_tokens=[proposal.tokens[0]],
                        bonus_token=9,
                    )
                    for proposal in proposals
                ]

        settings = {
            "run_id": "run-a",
            "target_session_namespace": "target-ns",
            "target_linear_verify_backend": "session_block",
            "target_linear_batch_session_max_group_size": 8,
            "target_url": "http://target",
            "max_new_tokens": 2,
            "decoding": {"mode": "sampling", "seed": 17},
            "classic_spec_max_draft_tokens": 2,
            "classic_spec_allow_bonus": True,
            "classic_spec_linear_verify_backend": None,
        }
        draft_runner = FakeDraftRunner()
        verifier = FakeVerifier()

        recipe = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe("classic_spec")
        original_verifier_factory = self.runner._verifier_for_recipe
        self.runner._verifier_for_recipe = lambda settings, recipe: verifier
        try:
            result = self.runner._run_sync_recipe_method(
                recipe=recipe,
                settings=settings,
                method="classic_spec",
                prompts=[self.runner.PromptSpec(request_id="r0", prompt="p", prompt_ids=[1])],
                eos_token_ids=[],
                setup_events=[],
                draft_runners={"classic-draft": draft_runner},
            )
        finally:
            self.runner._verifier_for_recipe = original_verifier_factory

        proposal = verifier.proposals[0]
        self.assertEqual(result.request_results[0].output_token_ids, [proposal.tokens[0], 9])
        self.assertTrue(proposal.proposal_id.startswith("classic-spec-official:r0"))
        self.assertTrue(proposal.metadata["classic_spec_official"])
        self.assertEqual(proposal.metadata["decoding_mode"], "sampling")
        self.assertEqual(len(proposal.metadata["draft_token_distributions"]), len(proposal.tokens))
        self.assertEqual(len(proposal.metadata["draft_token_distributions"][0]), 4)
        self.assertAlmostEqual(sum(proposal.metadata["draft_token_distributions"][0]), 1.0)
        self.assertEqual(proposal.metadata["draft_sample_trace"][0]["token_id"], proposal.tokens[0])
        self.assertEqual(verifier.context.method_config["target_linear_verify_backend"], "session_block")
        self.assertEqual(type(self.runner._acceptance_policy_for_recipe(settings, recipe)).__name__, "SamplingPrefixAcceptancePolicy")

    def test_classic_spec_http_sampling_smoke_preserves_draft_distribution(self) -> None:
        captured: dict[str, object] = {}

        class FakeDraftModel:
            max_len = 32
            runner_id = "classic-draft"

            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                self.prefix_ids = list(prefix_ids)
                return [100.0, -100.0, -100.0, -100.0]

        class FakeDraftRunner:
            runner_id = "classic-draft"

            def __init__(self) -> None:
                self.model = FakeDraftModel()

        class FakeTargetModel:
            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                captured.setdefault("target_prefixes", []).append(list(prefix_ids))
                return [-100.0, 100.0, -100.0, -100.0]

        verifier = SamplingLinearVerifier(model=FakeTargetModel())

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                content_length = int(self.headers["Content-Length"])
                payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
                captured["path"] = self.path
                captured["payload"] = payload
                response = verifier.verify_request(LinearVerifyRequest.from_dict(payload))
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

        recipe = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe("classic_spec")
        strategy = self.runner._candidate_strategy_for_recipe({}, recipe)
        context = self.runner.RuntimeContext(
            run_config={"decoding": {"mode": "sampling", "seed": 23, "temperature": 1.0}},
        )
        session = self.runner.GenerationSession(
            request_id="classic-http",
            prompt_ids=[3],
            max_new_tokens=2,
            max_len=8,
        )
        proposal = strategy.propose(
            session,
            FakeDraftRunner(),
            self.runner.DraftBudget(max_tokens=1, max_branches=1),
            context,
        )

        client = self.runner.HttpLinearVerifierClient(base_url=f"http://127.0.0.1:{server.server_port}")
        result = client.verify_proposal(proposal, context)

        payload = captured["payload"]
        self.assertEqual(captured["path"], "/verify_linear")
        self.assertEqual(payload["decoding"]["mode"], "sampling")
        self.assertEqual(payload["decoding"]["seed"], 23)
        self.assertEqual(payload["draft_tokens"], proposal.tokens)
        self.assertEqual(payload["metadata"]["draft_token_distributions"], proposal.metadata["draft_token_distributions"])
        self.assertEqual(payload["metadata"]["draft_distribution_format"], "full_vocab")
        self.assertTrue(payload["metadata"]["classic_spec_official"])
        self.assertNotIn("draft_sample_trace", payload["metadata"])
        self.assertTrue(payload["metadata"]["linear_verify_transport_metadata_compacted"])
        self.assertEqual(result.accepted_prefix_len, 0)
        self.assertEqual(result.correction_token, 1)
        self.assertIsNone(result.bonus_token)
        self.assertTrue(result.metadata["sampling_verifier"])
        self.assertTrue(result.metadata["sampling_correction"])
        trace = result.metadata["sampling_trace"][0]
        self.assertEqual(trace["draft_token"], proposal.tokens[0])
        self.assertAlmostEqual(
            trace["draft_prob"],
            proposal.metadata["draft_token_distributions"][0][proposal.tokens[0]],
        )
        self.assertLess(trace["accept_probability"], 1e-6)

    def test_classic_spec_topk_draft_can_emit_sparse_distribution_metadata(self) -> None:
        class FakeDraftModel:
            max_len = 32
            runner_id = "classic-draft"

            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                del prefix_ids
                return [0.0, 4.0, 1.0, -1.0]

        class FakeDraftRunner:
            runner_id = "classic-draft"

            def __init__(self) -> None:
                self.model = FakeDraftModel()

        recipe = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe("classic_spec")
        strategy = self.runner._candidate_strategy_for_recipe({}, recipe)
        context = self.runner.RuntimeContext(
            run_config={"decoding": {"mode": "sampling", "seed": 23, "temperature": 1.0, "top_k": 1}},
            method_config={
                "classic_spec_require_sparse_q": True,
                "classic_spec_draft_distribution_transport": "sparse",
            },
        )
        session = self.runner.GenerationSession(
            request_id="classic-sparse",
            prompt_ids=[3],
            max_new_tokens=2,
            max_len=8,
        )

        proposal = strategy.propose(
            session,
            FakeDraftRunner(),
            self.runner.DraftBudget(max_tokens=1, max_branches=1),
            context,
        )

        self.assertEqual(proposal.metadata["draft_distribution_format"], "sparse_nonzero")
        self.assertEqual(proposal.metadata["draft_distribution_vocab_size"], 4)
        self.assertEqual(proposal.metadata["draft_token_distribution_indices"], [[1]])
        self.assertEqual(proposal.metadata["draft_token_distribution_values"], [[1.0]])
        self.assertTrue(proposal.metadata["classic_spec_require_sparse_q"])
        self.assertNotIn("draft_token_distributions", proposal.metadata)
        self.assertEqual(proposal.tokens, [1])

    def test_classic_spec_require_sparse_q_rejects_full_vocab_distribution(self) -> None:
        class FakeDraftModel:
            max_len = 32
            runner_id = "classic-draft"

            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                del prefix_ids
                return [0.0, 0.5, 1.0, -0.5]

        class FakeDraftRunner:
            runner_id = "classic-draft"

            def __init__(self) -> None:
                self.model = FakeDraftModel()

        recipe = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe("classic_spec")
        strategy = self.runner._candidate_strategy_for_recipe({}, recipe)
        context = self.runner.RuntimeContext(
            run_config={"decoding": {"mode": "sampling", "seed": 23, "temperature": 1.0}},
            method_config={"classic_spec_require_sparse_q": True},
        )
        session = self.runner.GenerationSession(
            request_id="classic-require-sparse",
            prompt_ids=[3],
            max_new_tokens=2,
            max_len=8,
        )

        with self.assertRaisesRegex(ValueError, "require_sparse_q"):
            strategy.propose(
                session,
                FakeDraftRunner(),
                self.runner.DraftBudget(max_tokens=1, max_branches=1),
                context,
            )

    def test_classic_spec_uses_runner_sampled_draft_interface(self) -> None:
        class SampledDraftRunner:
            runner_id = "sampled-draft"
            model = None

            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def generate_sampled_tokens(self, **kwargs: object) -> DraftGeneration:
                self.calls.append(dict(kwargs))
                return DraftGeneration(
                    tokens=[2],
                    metadata={
                        "runner_id": self.runner_id,
                        "classic_spec_draft_backend": "fake_sampled_runner",
                        "draft_distribution_format": "sparse_nonzero",
                        "draft_distribution_vocab_size": 4,
                        "draft_token_distribution_indices": [[2]],
                        "draft_token_distribution_values": [[1.0]],
                        "draft_token_probs": [1.0],
                        "draft_token_logprobs": [0.0],
                        "draft_sample_trace": [{"step": 0, "token_id": 2, "draft_prob": 1.0}],
                        "draft_sampling_stop_reason": "max_tokens",
                    },
                )

        recipe = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe("classic_spec")
        strategy = self.runner._candidate_strategy_for_recipe({}, recipe)
        context = self.runner.RuntimeContext(
            run_config={"decoding": {"mode": "sampling", "seed": 23, "temperature": 1.0, "top_k": 1}},
            method_config={
                "classic_spec_require_sparse_q": True,
                "classic_spec_draft_distribution_transport": "sparse",
            },
        )
        session = self.runner.GenerationSession(
            request_id="classic-runner-sampled",
            prompt_ids=[3],
            max_new_tokens=2,
            max_len=8,
        )
        draft_runner = SampledDraftRunner()

        proposal = strategy.propose(
            session,
            draft_runner,
            self.runner.DraftBudget(max_tokens=1, max_branches=1),
            context,
        )

        self.assertEqual(proposal.tokens, [2])
        self.assertEqual(proposal.metadata["classic_spec_draft_backend"], "fake_sampled_runner")
        self.assertEqual(proposal.metadata["draft_distribution_format"], "sparse_nonzero")
        self.assertEqual(draft_runner.calls[0]["proposal_id"], proposal.proposal_id)
        self.assertEqual(draft_runner.calls[0]["decoding"]["top_k"], 1)
        self.assertEqual(draft_runner.calls[0]["metadata"]["classic_spec_draft_distribution_transport"], "sparse")

    def test_greedy_draft_runner_uses_graph_sampled_draft_when_available(self) -> None:
        class Capabilities:
            def to_dict(self) -> dict[str, object]:
                return {"backend_name": "fake_graph", "supports_kv_cache": True}

        class FakeGraphModel:
            runner_id = "fake-graph"
            device = "cuda:0"

            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def backend_capabilities(self) -> Capabilities:
                return Capabilities()

            def generate_sampled_tokens_graph(self, **kwargs: object) -> dict[str, object]:
                self.calls.append(dict(kwargs))
                return {
                    "tokens": [5],
                    "metadata": {
                        "runner_id": "fake-graph",
                        "classic_spec_draft_backend": "qwen3_graph_sampled_kv",
                        "graph_sampled_draft": True,
                        "explicit_kv_cache": True,
                        "draft_distribution_format": "sparse_nonzero",
                        "draft_distribution_vocab_size": 8,
                        "draft_token_distribution_indices": [[5, 3]],
                        "draft_token_distribution_values": [[0.75, 0.25]],
                        "draft_token_probs": [0.75],
                        "draft_token_logprobs": [-0.2876820724517809],
                        "draft_sample_trace": [{"step": 0, "token_id": 5, "draft_prob": 0.75}],
                        "draft_sampling_stop_reason": "max_tokens",
                    },
                }

        model = FakeGraphModel()
        runner = GreedyDraftRunner(model=model)
        generation = runner.generate_sampled_tokens(
            prefix_ids=[1, 2, 3],
            max_tokens=1,
            request_id="req-graph",
            proposal_id="proposal-graph",
            decoding={"mode": "sampling", "seed": 7, "temperature": 1.0, "top_k": 2},
            metadata={"classic_spec_require_sparse_q": True},
        )

        self.assertEqual(generation.tokens, [5])
        self.assertTrue(generation.metadata["graph_sampled_draft"])
        self.assertTrue(generation.metadata["explicit_kv_cache"])
        self.assertEqual(generation.metadata["draft_distribution_format"], "sparse_nonzero")
        self.assertEqual(model.calls[0]["prefix_ids"], [1, 2, 3])
        self.assertEqual(model.calls[0]["proposal_id"], "proposal-graph")
        self.assertEqual(model.calls[0]["decoding"]["top_k"], 2)

    def test_classic_spec_dynamic_lookahead_uses_hf_heuristic(self) -> None:
        class FakeDraftModel:
            max_len = 32
            runner_id = "classic-draft"

            def next_token_logits(self, prefix_ids: list[int]) -> list[float]:
                del prefix_ids
                return [0.0, 4.0, 1.0, -1.0]

        class FakeDraftRunner:
            runner_id = "classic-draft"

            def __init__(self) -> None:
                self.model = FakeDraftModel()

        recipe = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe("classic_spec")
        component_state = {"classic_spec_dynamic_state": {"req-dyn": 2}}
        strategy = self.runner._candidate_strategy_for_recipe({}, recipe, component_state)
        policy = self.runner._acceptance_policy_for_recipe({}, recipe, component_state)
        context = self.runner.RuntimeContext(
            run_config={"decoding": {"mode": "sampling", "seed": 23, "temperature": 1.0, "top_k": 1}},
            method_config={
                "classic_spec_dynamic_lookahead_enabled": True,
                "classic_spec_dynamic_lookahead_initial_tokens": 2,
                "classic_spec_dynamic_lookahead_min_tokens": 1,
                "classic_spec_dynamic_lookahead_max_tokens": 4,
            },
        )
        session = self.runner.GenerationSession(
            request_id="req-dyn",
            prompt_ids=[3],
            max_new_tokens=8,
            max_len=16,
        )

        proposal = strategy.propose(
            session,
            FakeDraftRunner(),
            self.runner.DraftBudget(max_tokens=4, max_branches=1),
            context,
        )
        self.assertEqual(len(proposal.tokens), 2)
        self.assertTrue(proposal.metadata["classic_spec_dynamic_lookahead"])

        accepted_all = VerificationResult(
            request_id="req-dyn",
            proposal_id=proposal.proposal_id,
            shape=proposal.shape,
            accepted_prefix_len=len(proposal.tokens),
            verified_tokens=list(proposal.tokens),
            bonus_token=2,
            metadata={"sampling_verifier": True, "sampling_stop_reason": "all_accepted_bonus_sampled"},
        )
        accepted = policy.accept(proposal, accepted_all, context)
        self.assertEqual(accepted.metadata["classic_spec_dynamic_lookahead_next"], 4)
        self.assertEqual(component_state["classic_spec_dynamic_state"]["req-dyn"], 4)

        proposal_after_accept = strategy.propose(
            session,
            FakeDraftRunner(),
            self.runner.DraftBudget(max_tokens=4, max_branches=1),
            context,
        )
        self.assertEqual(len(proposal_after_accept.tokens), 4)

        rejected = VerificationResult(
            request_id="req-dyn",
            proposal_id=proposal_after_accept.proposal_id,
            shape=proposal_after_accept.shape,
            accepted_prefix_len=1,
            verified_tokens=[proposal_after_accept.tokens[0], 0],
            correction_token=0,
            metadata={"sampling_verifier": True, "sampling_stop_reason": "sampling_rejected"},
        )
        rejected_accept = policy.accept(proposal_after_accept, rejected, context)
        self.assertEqual(rejected_accept.metadata["classic_spec_dynamic_lookahead_next"], 3)
        self.assertEqual(component_state["classic_spec_dynamic_state"]["req-dyn"], 3)

    def test_sled_async_recipe_builds_async_runtime_components(self) -> None:
        settings = self.runner._settings(SimpleNamespace(**_empty_args()), {})
        recipe = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe("sled_async")

        budget = self.runner._draft_budget_for_recipe(settings, recipe)
        scheduler = self.runner._scheduler_for_recipe(recipe, budget)
        candidate_strategy = self.runner._candidate_strategy_for_recipe(settings, recipe)
        acceptance_policy = self.runner._acceptance_policy_for_recipe(settings, recipe)
        planning_policy = self.runner._planning_policy_for_recipe(settings, recipe, budget)
        proactive_policy = self.runner._proactive_policy_for_recipe(settings, recipe)
        reconcile_policy = self.runner._reconcile_policy_for_recipe(recipe)
        method_config = self.runner._method_config_for_recipe(settings, recipe)

        self.assertEqual(recipe.runtime, "async_overlap")
        self.assertEqual(recipe.draft_strategy, "confidence_linear")
        self.assertEqual(recipe.verify_strategy, "linear_batch")
        self.assertEqual(recipe.scheduler_strategy, "sled_static_queue")
        self.assertEqual(recipe.acceptance_policy, "greedy_prefix")
        self.assertEqual(budget.max_tokens, settings["sled_max_speculation_tokens"])
        self.assertEqual(budget.max_branches, 1)
        self.assertEqual(type(scheduler).__name__, "RoundRobinRequestScheduler")
        self.assertEqual(type(candidate_strategy).__name__, "SLEDDynamicCandidateStrategy")
        self.assertEqual(candidate_strategy.confidence_threshold, settings["sled_confidence_threshold"])
        self.assertEqual(type(acceptance_policy).__name__, "GreedyPrefixAcceptancePolicy")
        self.assertEqual(type(planning_policy).__name__, "SLEDPlanningPolicy")
        self.assertEqual(type(proactive_policy).__name__, "SLEDAsyncDraftPolicy")
        self.assertEqual(type(reconcile_policy).__name__, "SLEDAsyncReconcilePolicy")
        self.assertEqual(method_config["sled_static_queue_enabled"], settings["sled_static_queue_enabled"])
        self.assertEqual(method_config["sled_confidence_threshold"], settings["sled_confidence_threshold"])

    def test_specedge_pipeline_recipe_builds_tree_runtime_components(self) -> None:
        settings = self.runner._settings(
            SimpleNamespace(**_empty_args()),
            {"target": {"tree_verify_mode": "auto_single_full_prefill"}},
        )
        recipe = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe("specedge_pipeline")
        sessions = [
            self.runner.GenerationSession(
                request_id="r0",
                prompt_ids=[1],
                max_new_tokens=4,
                max_len=32,
                eos_token_ids=[],
            )
        ]

        component_state = self.runner._component_state_for_recipe(settings, recipe, sessions)
        method_config = self.runner._prepare_method_config_for_recipe(
            settings=settings,
            recipe=recipe,
            method_config=self.runner._method_config_for_recipe(settings, recipe),
            component_state=component_state,
            request_count=len(sessions),
        )
        budget = self.runner._draft_budget_for_recipe(settings, recipe)
        scheduler = self.runner._scheduler_for_recipe(recipe, budget)
        candidate_strategy = self.runner._candidate_strategy_for_recipe(settings, recipe, component_state)
        acceptance_policy = self.runner._acceptance_policy_for_recipe(settings, recipe, component_state)
        verifier = self.runner._verifier_for_recipe(settings, recipe)
        planning_policy = self.runner._planning_policy_for_recipe(
            settings,
            recipe,
            budget,
            component_state,
        )
        proactive_policy = self.runner._proactive_policy_for_recipe(settings, recipe, component_state)
        reconcile_policy = self.runner._reconcile_policy_for_recipe(recipe, component_state)
        run_config = self.runner._run_config_for_recipe(
            settings=settings,
            recipe=recipe,
            method="specedge_pipeline",
            eos_token_ids=[],
            method_config=method_config,
            draft_worker_count=1,
        )

        official_state = component_state["official_specedge_state"]
        self.assertEqual(recipe.runtime, "async_overlap")
        self.assertEqual(recipe.draft_strategy, "specedge_tree")
        self.assertEqual(recipe.verify_strategy, "tree_batch")
        self.assertEqual(recipe.scheduler_strategy, "tree_budget")
        self.assertEqual(recipe.acceptance_policy, "tree_accept")
        self.assertEqual(budget.max_tokens, settings["tree_max_depth"])
        self.assertEqual(budget.max_branches, settings["tree_branch_width"])
        self.assertEqual(type(scheduler).__name__, "RoundRobinRequestScheduler")
        self.assertEqual(type(verifier).__name__, "HttpTreeVerifierClient")
        self.assertEqual(type(candidate_strategy).__name__, "SpecEdgeOfficialCandidateStrategy")
        self.assertEqual(type(acceptance_policy).__name__, "SpecEdgeOfficialAcceptancePolicy")
        self.assertEqual(type(planning_policy).__name__, "SpecEdgePipelinePlanningPolicy")
        self.assertEqual(type(proactive_policy).__name__, "SpecEdgeOfficialProactiveDraftPolicy")
        self.assertEqual(type(reconcile_policy).__name__, "SpecEdgeOfficialReconcilePolicy")
        self.assertIs(candidate_strategy.state, official_state)
        self.assertIs(acceptance_policy.state, official_state)
        self.assertIs(planning_policy.official_state, official_state)
        self.assertIs(proactive_policy.state, official_state)
        self.assertIs(reconcile_policy.state, official_state)
        self.assertTrue(method_config["official_specedge_state"])
        self.assertEqual(method_config["target_tree_verify_mode"], "full_prefill")
        self.assertEqual(run_config["target_tree_verify_mode"], "full_prefill")
        self.assertNotIn("target_linear_verify_backend", run_config)

    def test_dip_sd_recipe_builds_distributed_runtime_components(self) -> None:
        settings = self.runner._settings(SimpleNamespace(**_empty_args()), {})
        recipe = self.runner.DEFAULT_METHOD_REGISTRY.get_recipe("dip_sd")
        component_state: dict[str, object] = {}

        budget = self.runner._draft_budget_for_recipe(settings, recipe)
        scheduler = self.runner._scheduler_for_recipe(recipe, budget)
        candidate_strategy = self.runner._candidate_strategy_for_recipe(settings, recipe, component_state)
        acceptance_policy = self.runner._acceptance_policy_for_recipe(settings, recipe, component_state)
        verifier = self.runner._verifier_for_recipe(settings, recipe)
        method_config = self.runner._method_config_for_recipe(settings, recipe)
        planning_policy = self.runner._planning_policy_for_recipe(
            settings,
            recipe,
            budget,
            component_state,
        )

        self.assertEqual(recipe.runtime, "distributed_stage")
        self.assertEqual(recipe.draft_strategy, "linear_greedy")
        self.assertEqual(recipe.verify_strategy, "linear_batch")
        self.assertEqual(recipe.scheduler_strategy, "dip_sd_stage")
        self.assertEqual(recipe.acceptance_policy, "greedy_prefix")
        self.assertEqual(budget.max_tokens, settings["dip_sd_max_draft_length"])
        self.assertEqual(budget.max_branches, 1)
        self.assertEqual(type(scheduler).__name__, "RoundRobinRequestScheduler")
        self.assertEqual(type(candidate_strategy).__name__, "LinearCandidateStrategy")
        self.assertEqual(candidate_strategy.proposal_prefix, "dip-sd-linear")
        self.assertEqual(type(acceptance_policy).__name__, "GreedyPrefixAcceptancePolicy")
        self.assertEqual(type(verifier).__name__, "HttpLinearVerifierClient")
        self.assertEqual(type(planning_policy).__name__, "DiPSDPlanningPolicy")
        self.assertEqual(planning_policy.max_draft_length, settings["dip_sd_max_draft_length"])
        self.assertEqual(method_config["dip_sd_solver"], settings["dip_sd_solver"])
        self.assertEqual(
            method_config["target_linear_verify_backend"],
            settings["target_linear_verify_backend"],
        )

    def test_target_linear_batch_session_group_size_setting_is_optional(self) -> None:
        settings = self.runner._settings(
            SimpleNamespace(**_empty_args()),
            {"target": {"linear_batch_session_max_group_size": 2}},
        )

        self.assertEqual(settings["target_linear_batch_session_max_group_size"], 2)

    def test_target_backend_diagnostic_settings_are_optional(self) -> None:
        settings = self.runner._settings(
            SimpleNamespace(**_empty_args()),
            {
                "target": {
                    "linear_verify_backend": "prefix",
                    "tree_verify_mode": "batch",
                }
            },
        )

        self.assertEqual(settings["target_linear_verify_backend"], "prefix")
        self.assertEqual(settings["target_tree_verify_mode"], "batch")

    def test_target_tree_verify_auto_single_full_prefill_resolution(self) -> None:
        self.assertEqual(
            self.runner._resolve_target_tree_verify_mode("auto_single_full_prefill", 1),
            "full_prefill",
        )
        self.assertEqual(
            self.runner._resolve_target_tree_verify_mode("auto_single_full_prefill", 8),
            "batch",
        )
        self.assertEqual(
            self.runner._resolve_target_tree_verify_mode("batch", 1),
            "batch",
        )

    def test_dip_sd_cli_overrides_are_loaded(self) -> None:
        args = _empty_args()
        args.update(
            {
                "dip_sd_min_batch_count": 1,
                "dip_sd_max_batch_count": 1,
                "dip_sd_initial_draft_length": 4,
                "dip_sd_max_draft_length": 4,
                "dip_sd_min_draft_length": 1,
                "dip_sd_prefetch_min_tokens": 1,
                "dip_sd_prefetch_max_tokens": 4,
                "dip_sd_prefetch_use_source_budget_floor": True,
            }
        )

        settings = self.runner._settings(
            SimpleNamespace(**args),
            {
                "dip_sd": {
                    "min_batch_count": 2,
                    "max_batch_count": 8,
                    "initial_draft_length": 7,
                    "max_draft_length": 8,
                    "prefetch_min_tokens": 2,
                    "prefetch_max_tokens": 8,
                    "prefetch_use_source_budget_floor": False,
                    "prefetch_allow_short_reuse": False,
                    "prefetch_min_planned_batch_count": 2,
                    "prefetch_min_worker_count": 3,
                }
            },
        )

        self.assertEqual(settings["dip_sd_min_batch_count"], 1)
        self.assertEqual(settings["dip_sd_max_batch_count"], 1)
        self.assertEqual(settings["dip_sd_initial_draft_length"], 4)
        self.assertEqual(settings["dip_sd_max_draft_length"], 4)
        self.assertEqual(settings["dip_sd_min_draft_length"], 1)
        self.assertEqual(settings["dip_sd_prefetch_min_tokens"], 1)
        self.assertEqual(settings["dip_sd_prefetch_max_tokens"], 4)
        self.assertTrue(settings["dip_sd_prefetch_use_source_budget_floor"])
        self.assertFalse(settings["dip_sd_prefetch_allow_short_reuse"])
        self.assertEqual(settings["dip_sd_prefetch_min_planned_batch_count"], 2)
        self.assertEqual(settings["dip_sd_prefetch_min_worker_count"], 3)

    def test_sampling_decoding_selects_sampling_acceptance_policy(self) -> None:
        settings = self.runner._settings(
            SimpleNamespace(**_empty_args()),
            {
                "generation": {
                    "decoding": {
                        "mode": "sampling",
                        "temperature": 0.7,
                        "seed": 123,
                    }
                }
            },
        )

        policy = self.runner._linear_acceptance_policy(settings)

        self.assertEqual(settings["decoding"]["mode"], "sampling")
        self.assertEqual(settings["decoding"]["temperature"], 0.7)
        self.assertEqual(settings["target_only_baseline"], "target_only_sampling")
        self.assertEqual(policy.__class__.__name__, "SamplingPrefixAcceptancePolicy")

    def test_classic_spec_methods_default_to_target_only_sampling_baseline(self) -> None:
        settings = self.runner._settings(
            SimpleNamespace(**_empty_args()),
            {"run": {"methods": ["target_only", "classic_spec"]}},
        )

        self.assertEqual(settings["methods"], ["target_only", "classic_spec"])
        self.assertEqual(settings["target_only_baseline"], "target_only_sampling")

    def test_classic_spec_sparse_topk_config_flows_to_method_config(self) -> None:
        settings = self.runner._settings(
            SimpleNamespace(**_empty_args()),
            {
                "run": {"methods": ["classic_spec"]},
                "classic_spec": {
                    "require_sparse_q": True,
                    "draft_distribution_transport": "sparse",
                    "decoding": {
                        "mode": "sampling",
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": 64,
                    },
                },
            },
        )
        method_config = self.runner._classic_spec_method_config(settings)

        self.assertTrue(method_config["classic_spec_require_sparse_q"])
        self.assertEqual(method_config["classic_spec_draft_distribution_transport"], "sparse")
        self.assertEqual(method_config["decoding"]["mode"], "sampling")
        self.assertEqual(method_config["decoding"]["top_k"], 64)
        self.assertEqual(settings["decoding"]["mode"], "sampling")
        self.assertEqual(settings["decoding"]["top_k"], 64)

    def test_target_only_sampling_request_carries_decoding_metadata(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeTargetOnlyClient:
            def __init__(self, *, base_url: str) -> None:
                self.base_url = base_url

            def generate(self, **kwargs: object) -> tuple[object, dict[str, object]]:
                calls.append({"base_url": self.base_url, **dict(kwargs)})
                return (
                    SimpleNamespace(
                        request_id=kwargs["request_id"],
                        generated_tokens=[7],
                        stop_reason="length",
                        metadata={"target_only_backend": "target_only_sampling"},
                        timing={"target_generate_mode": "target_only_sampling"},
                    ),
                    {"client_events": []},
                )

        original_client = self.runner.HttpGreedyGeneratorClient
        self.runner.HttpGreedyGeneratorClient = FakeTargetOnlyClient
        try:
            result = self.runner._run_target_only(
                settings={
                    "run_id": "sampling-run",
                    "target_url": "http://target",
                    "target_only_baseline": "target_only_sampling",
                    "max_new_tokens": 1,
                    "decoding": {"mode": "sampling", "seed": 17, "temperature": 1.0},
                },
                prompts=[self.runner.PromptSpec(request_id="req-1", prompt="", prompt_ids=[3])],
                eos_token_ids=[9],
                setup_events=[],
            )
        finally:
            self.runner.HttpGreedyGeneratorClient = original_client

        self.assertEqual(result.request_results[0].output_token_ids, [7])
        metadata = calls[0]["metadata"]
        self.assertEqual(metadata["target_only_baseline"], "target_only_sampling")
        self.assertEqual(metadata["decoding"], {"mode": "sampling", "seed": 17, "temperature": 1.0})
        self.assertEqual(metadata["decoding_mode"], "sampling")

    def test_sampling_acceptance_marks_rejection_correction_and_commits_sampled_cache(self) -> None:
        class CommitModel:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def commit_greedy_draft_acceptance(self, **kwargs: object) -> dict[str, object]:
                self.calls.append(dict(kwargs))
                return {"greedy_draft_accept_cache_commit": True}

        model = CommitModel()
        policy = self.runner.SamplingPrefixAcceptancePolicy()
        proposal = CandidateProposal(
            proposal_id="classic:p0",
            request_id="req-1",
            worker_id="draft-0",
            shape="linear",
            tokens=[4, 5],
            metadata={"runner_id": "draft-0", "prefix_ids": [1, 2]},
        )
        verification = VerificationResult(
            request_id="req-1",
            proposal_id="classic:p0",
            shape="linear",
            accepted_prefix_len=1,
            verified_tokens=[4, 9],
            correction_token=9,
            metadata={
                "sampling_verifier": True,
                "sampling_correction": True,
                "sampling_stop_reason": "sampling_rejected",
                "sampling_rejected_at": 1,
                "sampling_correction_token": 9,
                "fixed_seed_reproducible": True,
            },
        )

        accepted = policy.accept(proposal, verification, self.runner.RuntimeContext())
        committed = policy.commit_acceptance(
            proposal,
            verification,
            accepted,
            self.runner.RuntimeContext(),
            draft_runners={"draft-0": SimpleNamespace(model=model)},
        )

        self.assertEqual(accepted.accepted_tokens, [4])
        self.assertEqual(accepted.rejected_tokens, [5])
        self.assertEqual(accepted.correction_token, 9)
        self.assertIsNone(accepted.bonus_token)
        self.assertEqual(accepted.output_token_ids, [4, 9])
        self.assertEqual(accepted.metadata["sampling_target_sample_role"], "rejection_correction")
        self.assertEqual(accepted.metadata["sampling_target_sample_token"], 9)
        self.assertEqual(accepted.metadata["sampling_rejected_at"], 1)
        self.assertEqual(accepted.metadata["sampling_correction_token"], 9)
        self.assertEqual(accepted.metadata["output_token_roles"], ["accepted_draft", "rejection_correction"])
        self.assertTrue(accepted.metadata["classic_spec_official_acceptance"])
        self.assertEqual(
            model.calls,
            [
                {
                    "request_id": "req-1",
                    "runner_id": "draft-0",
                    "prefix_ids": [1, 2],
                    "draft_tokens": [4, 5],
                    "accepted_tokens": [4],
                    "bonus_token": 9,
                }
            ],
        )
        self.assertTrue(committed.metadata["sampling_draft_cache_commit"]["sampling_draft_cache_commit"])
        self.assertEqual(
            committed.metadata["sampling_draft_cache_commit"]["sampling_target_sample_role"],
            "rejection_correction",
        )
        self.assertEqual(committed.metadata["sampling_draft_cache_commit"]["sampling_target_sample_token"], 9)

    def test_sampling_acceptance_marks_all_accepted_bonus(self) -> None:
        policy = self.runner.SamplingPrefixAcceptancePolicy()
        proposal = CandidateProposal(
            proposal_id="classic:p1",
            request_id="req-1",
            worker_id="draft-0",
            shape="linear",
            tokens=[4, 5],
            metadata={"runner_id": "draft-0", "prefix_ids": [1, 2]},
        )
        verification = VerificationResult(
            request_id="req-1",
            proposal_id="classic:p1",
            shape="linear",
            accepted_prefix_len=2,
            verified_tokens=[4, 5],
            bonus_token=8,
            metadata={
                "sampling_verifier": True,
                "sampling_correction": False,
                "sampling_stop_reason": "all_accepted_bonus_sampled",
                "sampling_bonus_token": 8,
            },
        )

        accepted = policy.accept(proposal, verification, self.runner.RuntimeContext())

        self.assertEqual(accepted.accepted_tokens, [4, 5])
        self.assertEqual(accepted.rejected_tokens, [])
        self.assertEqual(accepted.output_token_ids, [4, 5, 8])
        self.assertEqual(accepted.metadata["sampling_target_sample_role"], "all_accepted_bonus")
        self.assertEqual(accepted.metadata["sampling_bonus_token"], 8)
        self.assertEqual(
            accepted.metadata["output_token_roles"],
            ["accepted_draft", "accepted_draft", "all_accepted_bonus"],
        )

    def test_old_fast_path_experiment_flags_default_off(self) -> None:
        settings = self.runner._settings(SimpleNamespace(**_empty_args()), {})

        self.assertFalse(settings["specedge_force_tree_choice_guard"])
        self.assertFalse(settings["specedge_proactive_force_root_guard"])
        self.assertFalse(settings["specedge_proactive_force_tree_choice_guard"])
        self.assertFalse(settings["sled_async_skip_proactive_after_confidence_stop"])

    def test_low_parallelism_linear_fallback_settings_are_loaded(self) -> None:
        settings = self.runner._settings(
            SimpleNamespace(**_empty_args()),
            {
                "specedge": {
                    "proactive": {"enabled": False},
                    "low_parallelism_linear_fallback": {
                        "enabled": True,
                        "max_request_count": 2,
                        "max_worker_count": 1,
                    },
                },
                "dip_sd": {
                    "low_parallelism_linear_fallback": {
                        "enabled": True,
                        "max_request_count": 1,
                        "max_worker_count": 1,
                    }
                },
                "sled": {
                    "low_parallelism_linear_fallback": {
                        "enabled": True,
                        "max_request_count": 1,
                        "max_worker_count": 1,
                    }
                },
            },
        )

        self.assertFalse(settings["specedge_proactive_enabled"])
        self.assertTrue(
            self.runner._low_parallelism_linear_fallback_enabled(
                settings,
                "specedge",
                request_count=2,
                worker_count=8,
            )
        )
        self.assertFalse(
            self.runner._low_parallelism_linear_fallback_enabled(
                settings,
                "specedge",
                request_count=4,
                worker_count=8,
            )
        )
        self.assertTrue(
            self.runner._low_parallelism_linear_fallback_enabled(
                settings,
                "dip_sd",
                request_count=8,
                worker_count=1,
            )
        )
        self.assertTrue(
            self.runner._low_parallelism_linear_fallback_enabled(
                settings,
                "sled",
                request_count=1,
                worker_count=8,
            )
        )

    def test_distributed_pipeline_passes_target_linear_backend_settings(self) -> None:
        captured: dict[str, object] = {}

        class FakeEngine:
            def __init__(self, **kwargs: object) -> None:
                captured["init"] = kwargs

            def run(self, **kwargs: object) -> object:
                captured["run"] = kwargs
                return self_module.RuntimeRunResult(
                    request_results=[],
                    events=self_module.EventLogger(),
                )

        self_module = self.runner
        original_engine = self.runner.DistributedBatchPipelineRuntimeEngine
        self.runner.DistributedBatchPipelineRuntimeEngine = FakeEngine
        try:
            self.runner._run_distributed_pipeline_method(
                settings={
                    "run_id": "probe-run",
                    "target_session_namespace": "target-ns",
                    "target_linear_verify_backend": "prefix",
                    "target_linear_batch_session_max_group_size": 3,
                    "max_new_tokens": 8,
                    "target_url": "http://target",
                },
                method="dip_sd",
                prompts=[
                    self.runner.PromptSpec(
                        request_id="req-1",
                        prompt="",
                        prompt_ids=[1, 2, 3],
                    )
                ],
                eos_token_ids=[0],
                setup_events=[],
                draft_runners={"worker-1": SimpleNamespace(model=SimpleNamespace(max_len=128))},
                candidate_strategy=object(),
                acceptance_policy=object(),
                verifier=object(),
                budget=self.runner.DraftBudget(max_tokens=2),
                method_config={},
                planning_policy=None,
            )
        finally:
            self.runner.DistributedBatchPipelineRuntimeEngine = original_engine

        context = captured["run"]["context"]  # type: ignore[index]
        self.assertEqual(context.run_config["run_id"], "probe-run:dip_sd")
        self.assertEqual(context.run_config["target_session_run_id"], "target-ns:dip_sd")
        self.assertEqual(context.run_config["target_linear_verify_backend"], "prefix")
        self.assertEqual(context.run_config["target_linear_batch_session_max_group_size"], 3)

    def test_efficiency_metrics_include_linear_batch_session_decode_groups(self) -> None:
        result = self.runner.RuntimeRunResult(
            request_results=[
                self.runner.RuntimeRequestResult(
                    request_id="req-1",
                    output_token_ids=[11, 12],
                    proposals=["p1"],
                )
            ],
            events=self.runner.EventLogger(
                [
                    self.runner.PhaseEvent(
                        run_id="run",
                        request_id="req-1",
                        method="dip_sd",
                        phase="verify.http_total",
                        duration_ms=1.0,
                        start_ns=0,
                        end_ns=1_000_000,
                        metadata={
                            "response_timing": {
                                "target_forward_events": [
                                    {
                                        "kind": "linear_target_batch_session_qwen3_graph",
                                        "duration_ms": 0.4,
                                        "metadata": {
                                            "linear_batch_session_decode_group_size": 1,
                                        },
                                    },
                                    {
                                        "kind": "linear_target_batch_session_qwen3_graph",
                                        "duration_ms": 0.5,
                                        "metadata": {
                                            "linear_batch_session_decode_group_size": 3,
                                            "linear_batch_session_decode_group_split": True,
                                        },
                                    },
                                    {
                                        "kind": "linear_verify",
                                        "duration_ms": 0.6,
                                        "metadata": {
                                            "shared_forward_id": "shared-1",
                                            "linear_batch_session_decode_group_sizes": [2, 1],
                                            "linear_batch_session_decode_group_split_count": 1,
                                        },
                                    },
                                    {
                                        "kind": "linear_verify",
                                        "duration_ms": 0.6,
                                        "metadata": {
                                            "shared_forward_id": "shared-1",
                                            "linear_batch_session_decode_group_sizes": [2, 1],
                                            "linear_batch_session_decode_group_split_count": 1,
                                        },
                                    },
                                ],
                                "target_forward_total_ms": 0.9,
                            }
                        },
                    )
                ]
            ),
        )

        metrics = self.runner._method_efficiency_metrics(result)

        self.assertEqual(metrics["linear_batch_session_decode_group_count"], 4)
        self.assertEqual(metrics["linear_batch_session_decode_group_max_size"], 3)
        self.assertEqual(metrics["linear_batch_session_decode_group_mean_size"], 1.75)
        self.assertEqual(metrics["linear_batch_session_decode_group_gt1_count"], 2)
        self.assertEqual(metrics["linear_batch_session_decode_group_split_count"], 2)

    def test_warmup_types_only_cover_four_method_building_blocks(self) -> None:
        settings = {"specedge_official": True, "draft_warmup_types": None}
        self.assertEqual(
            self.runner._warmup_draft_types(["dip_sd", "sled_async"], settings=settings),
            ["greedy"],
        )
        self.assertEqual(
            self.runner._warmup_draft_types(["specedge_pipeline"], settings=settings),
            ["official_tree"],
        )
        self.assertEqual(
            self.runner._warmup_draft_types(
                ["specedge_pipeline", "sled_async", "dip_sd"],
                settings=settings,
            ),
            ["greedy", "official_tree"],
        )

    def test_dip_sd_offline_plan_table_files_merge_by_quality(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            slow = root / "slow.json"
            fast = root / "fast.json"
            slow.write_text(
                json.dumps(
                    {
                        "entries": {
                            "requests=2|workers=2|max_new=16|remaining=8|prefix<=32": {
                                "draft_lengths": [2, 2],
                                "preferred_batches": [[0, 1]],
                                "estimated_throughput_tokens_per_s": 7.0,
                                "observed_round_ids": [1],
                                "source_run_ids": ["slow-run"],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            fast.write_text(
                json.dumps(
                    {
                        "entries": {
                            "requests=2|workers=2|max_new=16|remaining=8|prefix<=32": {
                                "draft_lengths": [3, 2],
                                "preferred_batches": [[1], [0]],
                                "estimated_throughput_tokens_per_s": 12.0,
                                "estimated_pipeline_span_ms": 50.0,
                                "observed_round_ids": [3],
                                "source_run_ids": ["fast-run"],
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )

            table = self.runner._dip_sd_offline_plan_table_config(
                {"dip_sd": {"offline_plan_table_files": [str(slow), str(fast)]}},
                config_path=None,
            )

            entry = table["entries"]["requests=2|workers=2|max_new=16|remaining=8|prefix<=32"]
            self.assertEqual(entry["draft_lengths"], [3, 2])
            self.assertEqual(entry["preferred_batches"], [[1], [0]])
            self.assertEqual(entry["observed_round_ids"], [1, 3])
            self.assertEqual(entry["source_run_ids"], ["fast-run", "slow-run"])

    def test_combined_summary_reports_four_method_matches(self) -> None:
        summary = self.runner._build_combined_summary(
            {
                "target_only": {"req-1": [1, 2], "req-2": [3]},
                "specedge_pipeline": {"req-1": [1, 2], "req-2": [3]},
                "sled_async": {"req-1": [1, 2], "req-2": [4]},
                "dip_sd": {"req-1": [1, 2], "req-2": [3]},
            }
        )

        self.assertTrue(summary["matches_target_only"]["specedge_pipeline"])
        self.assertFalse(summary["matches_target_only"]["sled_async"])
        self.assertTrue(summary["matches_target_only"]["dip_sd"])
        self.assertFalse(summary["matches_by_request"]["req-2"]["sled_async"])
        self.assertEqual(summary["request_count"], 2)

    def test_combined_summary_accepts_sampling_distribution_gate(self) -> None:
        summary = self.runner._build_combined_summary(
            {
                "target_only": {"req-1": [1, 2]},
                "sled_async": {"req-1": [1, 9]},
            },
            method_results={
                "sled_async": self.runner.RuntimeRunResult(
                    request_results=[
                        self.runner.RuntimeRequestResult(
                            request_id="req-1",
                            output_token_ids=[1, 9],
                            proposals=["p1"],
                        )
                    ],
                    events=self.runner.EventLogger(
                        [
                            self.runner.PhaseEvent(
                                run_id="run",
                                request_id="req-1",
                                method="sled_async",
                                phase="accept.apply",
                                duration_ms=1.0,
                                proposal_id="p1",
                                metadata={
                                    "candidate_winner": True,
                                    "decoding_mode": "sampling",
                                    "sampling_verifier": True,
                                    "sampling_correction": True,
                                    "single_run_token_match_required": False,
                                    "fixed_seed_reproducible": True,
                                },
                            )
                        ]
                    ),
                )
            },
        )

        self.assertFalse(summary["matches_target_only"]["sled_async"])
        self.assertTrue(summary["correctness_gate_passed"]["sled_async"])
        self.assertEqual(summary["correctness_evaluation"]["sled_async"]["correctness_gate"], "sampling_distribution")
        self.assertFalse(summary["correctness_evaluation"]["sled_async"]["single_run_token_match_required"])

    def test_theory_checks_are_target_only_based(self) -> None:
        checks = self.runner._theory_checks(
            {
                "target_only": {"effective_total_ms": 100.0, "main_target_forward_call_count": 128},
                "specedge_pipeline": {
                    "effective_total_ms": 80.0,
                    "main_target_forward_call_count": 32,
                    "overlap_ratio": 0.9,
                    "avg_verify_batch_size": 8,
                    "tree_forward_batch_kinds": "tree_attention_batch_qwen3_graph",
                    "proactive_reused_token_count": 4,
                },
                "sled_async": {
                    "effective_total_ms": 75.0,
                    "main_target_forward_call_count": 10,
                    "queue_wait_total_ms": 20.0,
                },
                "dip_sd": {
                    "effective_total_ms": 70.0,
                    "main_target_forward_call_count": 15,
                    "dip_sd_solver_event_count": 2,
                    "draft_ready_wait_total_ms": 5.0,
                },
            },
            {"specedge_pipeline": True, "sled_async": True, "dip_sd": True},
        )

        self.assertEqual(checks["specedge_pipeline_speedup_vs_target_only"], 1.25)
        self.assertTrue(checks["sled_async_target_call_count_lte_target_only"])
        self.assertTrue(checks["sled_async_queue_wait_observed"])
        self.assertTrue(checks["dip_sd_solver_observed"])
        self.assertNotIn("tree_target_call_count_lte_linear", checks)

    def test_shared_draft_loader_passes_graph_capture_limits(self) -> None:
        calls: list[dict[str, object]] = []

        class FakeRunner:
            def backend_capabilities(self) -> SimpleNamespace:
                return SimpleNamespace(to_dict=lambda: {"backend_name": "fake"})

        original_loader = self.runner.load_causal_lm_runner

        def fake_loader(model_path: str, **kwargs: object) -> FakeRunner:
            calls.append({"model_path": model_path, **kwargs})
            return FakeRunner()

        self.runner.load_causal_lm_runner = fake_loader
        try:
            registry = self.runner._load_draft_registry(
                {
                    "draft_workers": [],
                    "draft_model_path": "/models/qwen3-small",
                    "draft_backend": "qwen3_graph",
                    "device": "cuda:0",
                    "torch_dtype": "fp16",
                    "device_map": None,
                    "allow_backend_fallback": False,
                    "draft_worker_count": 2,
                    "draft_max_graph_len": 128,
                    "draft_max_graph_tokens": 12,
                    "draft_max_graph_batch_size": 1,
                }
            )
        finally:
            self.runner.load_causal_lm_runner = original_loader

        self.assertEqual(calls[0]["max_graph_len"], 128)
        self.assertEqual(calls[0]["max_graph_tokens"], 12)
        self.assertEqual(calls[0]["max_graph_batch_size"], 1)
        workers = registry.to_metadata()["draft_workers"]
        self.assertEqual(len(workers), 2)
        self.assertEqual(workers[0]["max_graph_len"], 128)
        self.assertEqual(workers[0]["max_graph_tokens"], 12)
        self.assertEqual(workers[0]["max_graph_batch_size"], 1)


def _empty_args() -> dict[str, object]:
    names = [
        "config",
        "draft_model_path",
        "target_url",
        "target_urls",
        "target_required_replicas",
        "prompt",
        "prompts_file",
        "sample_count",
        "max_new_tokens",
        "draft_tokens",
        "classic_spec_max_draft_tokens",
        "classic_spec_linear_verify_backend",
        "tree_max_depth",
        "tree_branch_width",
        "tree_max_budget",
        "device",
        "torch_dtype",
        "device_map",
        "draft_backend",
        "draft_worker_count",
        "sled_confidence_threshold",
        "dip_sd_min_batch_count",
        "dip_sd_max_batch_count",
        "dip_sd_initial_draft_length",
        "dip_sd_max_draft_length",
        "dip_sd_min_draft_length",
        "dip_sd_prefetch_min_tokens",
        "dip_sd_prefetch_max_tokens",
        "dip_sd_calibration_profile",
        "methods",
        "run_id",
        "output_dir",
        "plot_formats",
        "sync_dest",
        "transport_uplink_mbps",
        "transport_downlink_mbps",
        "transport_rtt_ms",
    ]
    args = {name: None for name in names}
    args.update(
        {
            "use_sample_prompts": False,
            "no_backend_fallback": False,
            "no_zero_draft_fallback": False,
            "dip_sd_prefetch_use_source_budget_floor": False,
            "no_plots": False,
        }
    )
    return args


def _shutdown_server(server: HTTPServer, thread: threading.Thread) -> None:
    server.shutdown()
    thread.join(timeout=2)
    server.server_close()


if __name__ == "__main__":
    unittest.main()
