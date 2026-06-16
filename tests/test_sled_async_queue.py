import threading
import time
import unittest
from types import SimpleNamespace
from typing import Any

from specplatform.core import AcceptResult, CandidateProposal, DraftBudget, RuntimeContext, VerificationResult
from specplatform.draft import DraftGeneration
from specplatform.methods import (
    GreedyPrefixAcceptancePolicy,
    SLEDAsyncDraftPolicy,
    SLEDAsyncMethodComponents,
    SLEDAsyncReconcilePolicy,
    SLEDDynamicCandidateStrategy,
    SLEDPlanningPolicy,
    build_sled_async_method_components,
)
from specplatform.runtime import AsyncPipelineRuntimeEngine, GenerationSession
from specplatform.runtime.draft_execution import execute_draft_jobs
from specplatform.schedulers import (
    PoissonArrivalConfig,
    RoundRobinRequestScheduler,
    StaticQueueBatchPlanner,
    VerificationArrival,
    generate_poisson_arrivals,
    summarize_queue_batches,
)


class SLEDAsyncQueueTest(unittest.TestCase):
    def test_sled_planning_adapts_confidence_threshold_for_low_request_batches(self) -> None:
        sessions = [
            GenerationSession(request_id=f"r{index}", prompt_ids=[1], max_new_tokens=16, max_len=32)
            for index in range(2)
        ]
        resources = SimpleNamespace(
            draft_worker_ids=["edge-0", "edge-1"],
            draft_worker_metadata={
                "edge-0": {"runner_id": "edge-0"},
                "edge-1": {"runner_id": "edge-1"},
            },
        )
        context = RuntimeContext(
            run_config={
                "run_id": "run-a:sled_async",
                "target_session_run_id": "namespace-a:sled_async",
                "target_linear_batch_session_max_group_size": 2,
            },
            method_config={
                "sled_confidence_threshold": 0.6,
                "sled_adaptive_confidence_threshold_enabled": True,
                "sled_adaptive_confidence_threshold": 0.3,
                "sled_adaptive_confidence_max_request_count": 2,
                "sled_adaptive_confidence_min_worker_count": 2,
                "sled_adaptive_confidence_include_single_request": True,
            }
        )

        hints = SLEDPlanningPolicy(max_speculation_tokens=4, max_depth=8).plan(
            sessions,
            resources,
            history=None,
            context=context,
        )

        self.assertEqual(hints.metadata["confidence_threshold"], 0.3)
        self.assertTrue(hints.metadata["adaptive_confidence_threshold_applied"])
        for request_id in ("r0", "r1"):
            overrides = hints.metadata["draft_job_metadata_by_request"][request_id]["method_config_overrides"]
            self.assertEqual(overrides["sled_confidence_threshold"], 0.3)

        one_worker_hints = SLEDPlanningPolicy(max_speculation_tokens=4, max_depth=8).plan(
            sessions,
            SimpleNamespace(
                draft_worker_ids=["edge-0"],
                draft_worker_metadata={"edge-0": {"runner_id": "edge-0"}},
            ),
            history=None,
            context=context,
        )

        self.assertEqual(one_worker_hints.metadata["confidence_threshold"], 0.6)
        self.assertFalse(one_worker_hints.metadata["adaptive_confidence_threshold_applied"])

        single_request_hints = SLEDPlanningPolicy(max_speculation_tokens=4, max_depth=8).plan(
            [sessions[0]],
            SimpleNamespace(
                draft_worker_ids=["edge-0"],
                draft_worker_metadata={"edge-0": {"runner_id": "edge-0"}},
            ),
            history=None,
            context=context,
        )

        self.assertEqual(single_request_hints.metadata["confidence_threshold"], 0.3)
        self.assertTrue(single_request_hints.metadata["adaptive_confidence_threshold_applied"])

        high_load_policy = SLEDPlanningPolicy(max_speculation_tokens=4, max_depth=8)
        high_load_sessions = [
            GenerationSession(request_id=f"high-{index}", prompt_ids=[1], max_new_tokens=16, max_len=32)
            for index in range(4)
        ]
        high_load_policy.plan(
            high_load_sessions,
            resources,
            history=None,
            context=context,
        )
        high_tail_hints = high_load_policy.plan(
            [high_load_sessions[0]],
            resources,
            history=None,
            context=context,
        )

        self.assertEqual(high_tail_hints.metadata["initial_request_count"], 4)
        self.assertEqual(high_tail_hints.metadata["active_request_count"], 1)
        self.assertEqual(high_tail_hints.metadata["confidence_threshold"], 0.6)
        self.assertFalse(high_tail_hints.metadata["adaptive_confidence_threshold_applied"])

    def test_sled_draft_job_context_uses_planned_confidence_threshold(self) -> None:
        class Runner:
            runner_id = "edge-0"
            metadata = {"runner_id": "edge-0"}

            def generate_tokens_until_confidence_drop(self, **kwargs: Any) -> DraftGeneration:
                self.kwargs = dict(kwargs)
                return DraftGeneration(
                    tokens=[2, 3],
                    metadata={"runner_id": "edge-0", "dynamic_drafting": True},
                )

        sessions = [GenerationSession(request_id="r0", prompt_ids=[1], max_new_tokens=16, max_len=32)]
        resources = SimpleNamespace(
            draft_worker_ids=["edge-0"],
            draft_worker_metadata={"edge-0": {"runner_id": "edge-0"}},
        )
        context = RuntimeContext(
            run_config={
                "run_id": "run-a:sled_async",
                "target_session_run_id": "namespace-a:sled_async",
                "target_linear_batch_session_max_group_size": 2,
            },
            method_config={
                "sled_confidence_threshold": 0.6,
                "sled_adaptive_confidence_threshold_enabled": True,
                "sled_adaptive_confidence_threshold": 0.3,
                "sled_adaptive_confidence_max_request_count": 2,
                "sled_adaptive_confidence_min_worker_count": 2,
                "sled_adaptive_confidence_include_single_request": True,
            }
        )
        hints = SLEDPlanningPolicy(max_speculation_tokens=4, max_depth=8).plan(
            sessions,
            resources,
            history=None,
            context=context,
        )
        plan = RoundRobinRequestScheduler(default_budget=DraftBudget(max_tokens=4)).plan(
            active_sessions=sessions,
            resources=resources,
            hints=hints,
            context=context,
        )
        runner = Runner()

        results = execute_draft_jobs(
            jobs=plan.draft_jobs,
            sessions_by_id={"r0": sessions[0]},
            draft_runners={"edge-0": runner},
            candidate_strategy=SLEDDynamicCandidateStrategy(confidence_threshold=0.6),
            context=context,
            clock=time.perf_counter_ns,
        )

        self.assertEqual(runner.kwargs["confidence_threshold"], 0.3)
        self.assertEqual(results[0].proposal.shape, "linear")
        self.assertEqual(results[0].proposal.metadata["confidence_threshold"], 0.3)
        self.assertEqual(results[0].proposal.metadata["method"], "sled_dynamic")
        self.assertEqual(results[0].proposal.metadata["prefix_ids"], [1])
        self.assertEqual(results[0].proposal.metadata["target_session_run_id"], "namespace-a:sled_async")
        self.assertEqual(results[0].proposal.metadata["linear_batch_session_max_group_size"], 2)

    def test_sled_async_components_follow_standard_speculative_interfaces(self) -> None:
        components = build_sled_async_method_components(
            max_speculation_tokens=6,
            min_depth=1,
            max_depth=8,
            batch_size=2,
            confidence_threshold=0.4,
            proactive_tokens=3,
        )

        self.assertIsInstance(components, SLEDAsyncMethodComponents)
        self.assertIsInstance(components.candidate_strategy, SLEDDynamicCandidateStrategy)
        self.assertIsInstance(components.acceptance_policy, GreedyPrefixAcceptancePolicy)
        self.assertIsInstance(components.proactive_policy, SLEDAsyncDraftPolicy)
        self.assertIsInstance(components.reconcile_policy, SLEDAsyncReconcilePolicy)
        self.assertIsInstance(components.planning_policy, SLEDPlanningPolicy)
        self.assertEqual(components.default_budget.max_tokens, 6)
        self.assertEqual(components.default_budget.max_branches, 1)

        sessions = [
            GenerationSession(request_id="r0", prompt_ids=[1], max_new_tokens=8, max_len=32),
            GenerationSession(request_id="r1", prompt_ids=[1], max_new_tokens=8, max_len=32),
        ]
        hints = components.planning_policy.plan(
            sessions,
            SimpleNamespace(
                draft_worker_ids=["edge-0", "edge-1"],
                draft_worker_metadata={
                    "edge-0": {"runner_id": "edge-0"},
                    "edge-1": {"runner_id": "edge-1"},
                },
            ),
            history=None,
            context=RuntimeContext(),
        )

        self.assertEqual(hints.metadata["method_family"], "sled")
        self.assertTrue(hints.metadata["single_edge_device_per_request"])
        self.assertTrue(hints.metadata["shared_server_batch_verification"])

    def test_sled_planning_adapts_max_speculation_under_batch_pressure(self) -> None:
        sessions = [
            GenerationSession(request_id=f"r{index}", prompt_ids=[1], max_new_tokens=16, max_len=32)
            for index in range(2)
        ]
        resources = SimpleNamespace(
            draft_worker_ids=["edge-0", "edge-1"],
            draft_worker_metadata={
                "edge-0": {"runner_id": "edge-0"},
                "edge-1": {"runner_id": "edge-1"},
            },
        )
        policy = SLEDPlanningPolicy(max_speculation_tokens=4, max_depth=8, target_batch_size=8)

        hints = policy.plan(
            sessions,
            resources,
            history=None,
            context=RuntimeContext(
                method_config={
                    "sled_adaptive_max_speculation_enabled": True,
                    "sled_adaptive_max_speculation_tokens": 8,
                    "sled_adaptive_min_request_count": 2,
                    "sled_adaptive_min_worker_count": 2,
                }
            ),
        )

        self.assertEqual(hints.draft_lengths, {"r0": 8, "r1": 8})
        self.assertEqual(hints.metadata["configured_max_speculation_tokens"], 4)
        self.assertEqual(hints.metadata["max_speculation_tokens"], 8)
        self.assertTrue(hints.metadata["adaptive_max_speculation_applied"])

        one_worker_hints = SLEDPlanningPolicy(max_speculation_tokens=4, max_depth=8).plan(
            sessions,
            SimpleNamespace(
                draft_worker_ids=["edge-0"],
                draft_worker_metadata={"edge-0": {"runner_id": "edge-0"}},
            ),
            history=None,
            context=RuntimeContext(
                method_config={
                    "sled_adaptive_max_speculation_enabled": True,
                    "sled_adaptive_max_speculation_tokens": 8,
                    "sled_adaptive_min_request_count": 2,
                    "sled_adaptive_min_worker_count": 2,
                }
            ),
        )

        self.assertEqual(one_worker_hints.draft_lengths, {"r0": 4, "r1": 4})
        self.assertFalse(one_worker_hints.metadata["adaptive_max_speculation_applied"])

    def test_greedy_acceptance_commits_linear_graph_draft_cache(self) -> None:
        class Model:
            def __init__(self) -> None:
                self.calls: list[dict[str, Any]] = []

            def commit_greedy_draft_acceptance(self, **kwargs: Any) -> dict[str, Any]:
                self.calls.append(dict(kwargs))
                return {"greedy_draft_accept_cache_commit": True, "cache_token_count": 4}

        model = Model()
        policy = GreedyPrefixAcceptancePolicy()
        proposal = CandidateProposal(
            proposal_id="p1",
            request_id="r1",
            worker_id="edge-0",
            shape="linear",
            tokens=[3, 4],
            draft_length=2,
            metadata={"prefix_ids": [1, 2], "runner_id": "edge-0"},
        )
        verification = VerificationResult(request_id="r1", proposal_id="p1", shape="linear")
        accepted = AcceptResult(
            request_id="r1",
            proposal_id="p1",
            accepted_tokens=[3, 4],
            bonus_token=5,
            metadata={"accepted_count": 2},
        )

        committed = policy.commit_acceptance(
            proposal,
            verification,
            accepted,
            RuntimeContext(),
            draft_runners={"edge-0": SimpleNamespace(model=model)},
        )

        self.assertEqual(
            model.calls,
            [
                {
                    "request_id": "r1",
                    "runner_id": "edge-0",
                    "prefix_ids": [1, 2],
                    "draft_tokens": [3, 4],
                    "accepted_tokens": [3, 4],
                    "bonus_token": 5,
                }
            ],
        )
        self.assertTrue(committed.metadata["greedy_draft_model_commit"]["greedy_draft_accept_cache_commit"])
        self.assertEqual(committed.metadata["accepted_count"], 2)

    def test_sled_async_policy_continues_same_edge_stream_after_parent_tokens(self) -> None:
        class Runner:
            runner_id = "edge-0"
            metadata = {"runner_id": "edge-0"}

            def generate_tokens_until_confidence_drop(self, **kwargs: Any) -> DraftGeneration:
                self.kwargs = dict(kwargs)
                return DraftGeneration(
                    tokens=[5, 6],
                    metadata={
                        "runner_id": "edge-0",
                        "dynamic_drafting": True,
                        "dynamic_stop_reason": "max_tokens",
                    },
                )

        session = GenerationSession(request_id="r1", prompt_ids=[1, 2], max_new_tokens=4, max_len=16)
        proposal = CandidateProposal(
            proposal_id="p1",
            request_id="r1",
            worker_id="edge-0",
            shape="linear",
            tokens=[3, 4],
            draft_length=2,
            metadata={"prefix_ids": [1, 2], "runner_id": "edge-0"},
        )
        runner = Runner()

        proactive = SLEDAsyncDraftPolicy(default_max_tokens=3).propose_proactive(
            session,
            proposal,
            runner,
            RuntimeContext(
                run_config={
                    "run_id": "run-a:sled_async",
                    "target_session_run_id": "namespace-a:sled_async",
                    "target_linear_batch_session_max_group_size": 2,
                },
                method_config={"sled_confidence_threshold": 0.7},
            ),
        )

        self.assertIsNotNone(proactive)
        assert proactive is not None
        self.assertEqual(runner.kwargs["prefix_ids"], [1, 2, 3, 4])
        self.assertEqual(proactive.tokens, [5, 6])
        self.assertEqual(proactive.worker_id, "edge-0")
        self.assertEqual(proactive.metadata["prefix_ids"], [1, 2, 3, 4])
        self.assertEqual(proactive.metadata["target_session_run_id"], "namespace-a:sled_async")
        self.assertEqual(proactive.metadata["linear_batch_session_max_group_size"], 2)
        self.assertFalse(proactive.metadata["allow_bonus"])

    def test_sled_async_policy_skips_tail_after_low_confidence_stop(self) -> None:
        class Runner:
            runner_id = "edge-0"
            metadata = {"runner_id": "edge-0"}

            def __init__(self) -> None:
                self.called = False

            def generate_tokens_until_confidence_drop(self, **kwargs: Any) -> DraftGeneration:
                self.called = True
                return DraftGeneration(tokens=[5], metadata={"runner_id": "edge-0"})

        session = GenerationSession(request_id="r1", prompt_ids=[1, 2], max_new_tokens=4, max_len=16)
        proposal = CandidateProposal(
            proposal_id="p1",
            request_id="r1",
            worker_id="edge-0",
            shape="linear",
            tokens=[3],
            draft_length=1,
            metadata={
                "prefix_ids": [1, 2],
                "runner_id": "edge-0",
                "dynamic_stop_reason": "confidence_below_threshold",
            },
        )
        runner = Runner()

        proactive = SLEDAsyncDraftPolicy(default_max_tokens=3).propose_proactive(
            session,
            proposal,
            runner,
            RuntimeContext(method_config={"sled_async_skip_proactive_after_confidence_stop": True}),
        )

        self.assertIsNone(proactive)
        self.assertFalse(runner.called)

        proactive_when_disabled = SLEDAsyncDraftPolicy(default_max_tokens=3).propose_proactive(
            session,
            proposal,
            runner,
            RuntimeContext(),
        )

        self.assertIsNotNone(proactive_when_disabled)
        self.assertTrue(runner.called)

    def test_sled_reconcile_reuses_async_tail_when_target_bonus_matches_head(self) -> None:
        session = GenerationSession(request_id="r1", prompt_ids=[1], max_new_tokens=8, max_len=16)
        proposal = CandidateProposal(
            proposal_id="parent",
            request_id="r1",
            worker_id="edge-0",
            shape="linear",
            tokens=[2, 3],
            draft_length=2,
            metadata={"prefix_ids": [1]},
        )
        proactive = CandidateProposal(
            proposal_id="proactive",
            request_id="r1",
            worker_id="edge-0",
            shape="linear",
            tokens=[4, 5, 6],
            draft_length=3,
            metadata={"prefix_ids": [1, 2, 3]},
        )
        accept_result = AcceptResult(
            request_id="r1",
            proposal_id="parent",
            accepted_tokens=[2, 3],
            bonus_token=4,
        )
        session.append_tokens(accept_result.output_token_ids)

        result = SLEDAsyncReconcilePolicy().reconcile(
            session,
            proposal,
            VerificationResult(request_id="r1", proposal_id="parent", shape="linear"),
            accept_result,
            proactive,
            RuntimeContext(),
        )

        self.assertTrue(result.aligned)
        self.assertEqual(result.reused_token_count, 3)
        self.assertEqual(result.discarded_token_count, 0)
        self.assertIsNotNone(result.reused_proposal)
        assert result.reused_proposal is not None
        self.assertEqual(result.reused_proposal.tokens, [5, 6])
        self.assertEqual(result.reused_proposal.draft_length, 2)
        self.assertEqual(result.reused_proposal.metadata["prefix_ids"], [1, 2, 3, 4])
        self.assertEqual(result.metadata["reason"], "bonus_aligned_with_proactive_head")
        self.assertTrue(result.metadata["sled_async_bonus_aligned"])

    def test_sled_reconcile_discards_async_tail_when_bonus_does_not_match_head(self) -> None:
        session = GenerationSession(request_id="r1", prompt_ids=[1], max_new_tokens=8, max_len=16)
        proposal = CandidateProposal(
            proposal_id="parent",
            request_id="r1",
            worker_id="edge-0",
            shape="linear",
            tokens=[2, 3],
            draft_length=2,
            metadata={"prefix_ids": [1]},
        )
        proactive = CandidateProposal(
            proposal_id="proactive",
            request_id="r1",
            worker_id="edge-0",
            shape="linear",
            tokens=[7, 5, 6],
            draft_length=3,
            metadata={"prefix_ids": [1, 2, 3]},
        )
        accept_result = AcceptResult(
            request_id="r1",
            proposal_id="parent",
            accepted_tokens=[2, 3],
            bonus_token=4,
        )
        session.append_tokens(accept_result.output_token_ids)

        result = SLEDAsyncReconcilePolicy().reconcile(
            session,
            proposal,
            VerificationResult(request_id="r1", proposal_id="parent", shape="linear"),
            accept_result,
            proactive,
            RuntimeContext(),
        )

        self.assertFalse(result.aligned)
        self.assertIsNone(result.reused_proposal)
        self.assertEqual(result.discarded_token_count, 3)
        self.assertEqual(result.metadata["reason"], "prefix_mismatch_or_parent_rejected")

    def test_async_runtime_records_timeout_and_fallback_release(self) -> None:
        class ImmediateCandidateStrategy:
            def propose(
                self,
                session: GenerationSession,
                draft_runner: Any,
                budget: DraftBudget,
                context: RuntimeContext,
            ) -> CandidateProposal:
                del draft_runner, budget, context
                return CandidateProposal(
                    proposal_id=f"proposal:{session.request_id}",
                    request_id=session.request_id,
                    worker_id="edge-0",
                    shape="linear",
                    tokens=[2],
                    draft_length=1,
                    metadata={"prefix_ids": list(session.prefix_ids), "allow_bonus": False},
                )

        class SlowVerifier:
            def verify_batch(
                self,
                proposals: list[CandidateProposal],
                context: RuntimeContext | None = None,
            ) -> list[VerificationResult]:
                del context
                time.sleep(0.03)
                return [
                    VerificationResult(
                        request_id=proposal.request_id,
                        proposal_id=proposal.proposal_id,
                        shape=proposal.shape,
                        accepted_prefix_len=0,
                        verified_tokens=[9],
                        bonus_token=9,
                    )
                    for proposal in proposals
                ]

        class NoopProactive:
            def __init__(self) -> None:
                self.call_times: list[float] = []

            def propose_proactive(
                self,
                session: GenerationSession,
                proposal: CandidateProposal,
                draft_runner: Any,
                context: RuntimeContext,
            ) -> None:
                del session, proposal, draft_runner, context
                self.call_times.append(time.perf_counter())
                return None

        class DummyRunner:
            metadata = {"runner_id": "edge-0"}

        session = GenerationSession(request_id="r1", prompt_ids=[1], max_new_tokens=1, max_len=8)
        engine = AsyncPipelineRuntimeEngine(
            candidate_strategy=ImmediateCandidateStrategy(),
            acceptance_policy=GreedyPrefixAcceptancePolicy(),
            scheduler=RoundRobinRequestScheduler(default_budget=DraftBudget(max_tokens=1)),
            verifier=SlowVerifier(),
            proactive_policy=NoopProactive(),
            reconcile_policy=SLEDAsyncReconcilePolicy(),
        )

        result = engine.run(
            run_id="timeout-fallback",
            sessions=[session],
            draft_runners={"edge-0": DummyRunner()},
            context=RuntimeContext(
                run_config={"method": "sled_async"},
                method_config={
                    "sled_verify_timeout_ms": 1,
                    "sled_fallback_failure_threshold": 1,
                    "sled_enable_fallback_release": True,
                },
            ),
        )

        self.assertEqual(session.generated_ids, [2])
        phases = [event.phase for event in result.events.events]
        self.assertIn("verify.timeout", phases)
        self.assertIn("verify.fallback_release", phases)
        verify_batch = next(event for event in result.events.events if event.phase == "verify.batch_total")
        self.assertTrue(verify_batch.metadata["fallback_release"])
        self.assertEqual(verify_batch.metadata["fallback_released_token_count"], 1)

    def test_static_queue_batch_planner_batches_full_and_timeout_flushes(self) -> None:
        arrivals = [
            VerificationArrival("a0", "r0", "d0", arrival_ms=0.0, draft_length=2),
            VerificationArrival("a1", "r1", "d1", arrival_ms=1.0, draft_length=4),
            VerificationArrival("a2", "r2", "d2", arrival_ms=20.0, draft_length=3),
        ]

        batches = StaticQueueBatchPlanner(batch_size=2, max_wait_ms=5.0).plan(arrivals)

        self.assertEqual([batch.metadata["dispatch_reason"] for batch in batches], ["batch_full", "final_flush"])
        self.assertEqual([len(batch.arrivals) for batch in batches], [2, 1])
        self.assertEqual(batches[0].padded_draft_length, 4)
        self.assertEqual(batches[0].padding_token_count, 2)
        self.assertEqual(batches[0].queue_wait_ms_by_request, {"r0": 1.0, "r1": 0.0})
        self.assertEqual(batches[1].dispatch_ms, 25.0)

    def test_sled_async_runtime_uses_static_queue_to_replan_verify_batches(self) -> None:
        class ImmediateCandidateStrategy:
            def propose(
                self,
                session: GenerationSession,
                draft_runner: Any,
                budget: DraftBudget,
                context: RuntimeContext,
            ) -> CandidateProposal:
                del budget, context
                worker_id = str(getattr(draft_runner, "worker_id", "edge-0"))
                return CandidateProposal(
                    proposal_id=f"proposal:{session.request_id}",
                    request_id=session.request_id,
                    worker_id=worker_id,
                    shape="linear",
                    tokens=[2],
                    draft_length=1,
                    metadata={
                        "prefix_ids": list(session.prefix_ids),
                        "allow_bonus": False,
                        "runner_id": worker_id,
                    },
                )

        class RecordingVerifier:
            def __init__(self) -> None:
                self.batch_sizes: list[int] = []

            def verify_batch(
                self,
                proposals: list[CandidateProposal],
                context: RuntimeContext | None = None,
            ) -> list[VerificationResult]:
                del context
                self.batch_sizes.append(len(proposals))
                return [
                    VerificationResult(
                        request_id=proposal.request_id,
                        proposal_id=proposal.proposal_id,
                        shape=proposal.shape,
                        accepted_prefix_len=0,
                        verified_tokens=[9],
                        bonus_token=9,
                        timing={"response_timing": {"batch_size": len(proposals)}},
                    )
                    for proposal in proposals
                ]

        class NoopProactive:
            def __init__(self) -> None:
                self.call_times: list[float] = []

            def propose_proactive(
                self,
                session: GenerationSession,
                proposal: CandidateProposal,
                draft_runner: Any,
                context: RuntimeContext,
            ) -> None:
                del session, proposal, draft_runner, context
                self.call_times.append(time.perf_counter())
                return None

        class DummyRunner:
            def __init__(self, worker_id: str) -> None:
                self.worker_id = worker_id
                self.metadata = {"runner_id": worker_id}

        sessions = [
            GenerationSession(request_id=f"r{index}", prompt_ids=[1], max_new_tokens=1, max_len=8)
            for index in range(3)
        ]
        verifier = RecordingVerifier()
        engine = AsyncPipelineRuntimeEngine(
            candidate_strategy=ImmediateCandidateStrategy(),
            acceptance_policy=GreedyPrefixAcceptancePolicy(),
            scheduler=RoundRobinRequestScheduler(default_budget=DraftBudget(max_tokens=1)),
            verifier=verifier,
            proactive_policy=NoopProactive(),
            reconcile_policy=SLEDAsyncReconcilePolicy(),
        )

        result = engine.run(
            run_id="static-queue-runtime",
            sessions=sessions,
            draft_runners={f"edge-{index}": DummyRunner(f"edge-{index}") for index in range(3)},
            context=RuntimeContext(
                run_config={"method": "sled_async"},
                method_config={
                    "sled_static_queue_enabled": True,
                    "sled_batch_size": 2,
                    "sled_queue_pad_to_max_length": True,
                },
            ),
        )

        self.assertEqual(verifier.batch_sizes, [2, 1])
        phases = [event.phase for event in result.events.events]
        self.assertIn("scheduler.sled_static_queue", phases)
        queue_event = next(event for event in result.events.events if event.phase == "scheduler.sled_static_queue")
        self.assertEqual(queue_event.metadata["batch_count"], 2)
        self.assertTrue(queue_event.metadata["sled_static_queue"])
        verify_batches = [event for event in result.events.events if event.phase == "verify.batch_total"]
        self.assertEqual([event.metadata["target_batch_size"] for event in verify_batches], [2, 2])
        self.assertTrue(all(event.metadata["sled_static_queue"] for event in verify_batches))

    def test_sled_async_runtime_submits_static_queue_batches_concurrently(self) -> None:
        class ImmediateCandidateStrategy:
            def propose(
                self,
                session: GenerationSession,
                draft_runner: Any,
                budget: DraftBudget,
                context: RuntimeContext,
            ) -> CandidateProposal:
                del budget, context
                worker_id = str(getattr(draft_runner, "worker_id", "edge-0"))
                return CandidateProposal(
                    proposal_id=f"proposal:{session.request_id}",
                    request_id=session.request_id,
                    worker_id=worker_id,
                    shape="linear",
                    tokens=[2],
                    draft_length=1,
                    metadata={"prefix_ids": list(session.prefix_ids), "allow_bonus": False},
                )

        class ConcurrentVerifier:
            def __init__(self) -> None:
                self.active = 0
                self.max_active = 0
                self.lock = threading.Lock()

            def verify_batch(
                self,
                proposals: list[CandidateProposal],
                context: RuntimeContext | None = None,
            ) -> list[VerificationResult]:
                del context
                with self.lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                try:
                    time.sleep(0.03)
                    return [
                        VerificationResult(
                            request_id=proposal.request_id,
                            proposal_id=proposal.proposal_id,
                            shape=proposal.shape,
                            accepted_prefix_len=0,
                            verified_tokens=[9],
                            bonus_token=9,
                        )
                        for proposal in proposals
                    ]
                finally:
                    with self.lock:
                        self.active -= 1

        class NoopProactive:
            def __init__(self) -> None:
                self.call_times: list[float] = []

            def propose_proactive(
                self,
                session: GenerationSession,
                proposal: CandidateProposal,
                draft_runner: Any,
                context: RuntimeContext,
            ) -> None:
                del session, proposal, draft_runner, context
                self.call_times.append(time.perf_counter())
                return None

        class DummyRunner:
            def __init__(self, worker_id: str) -> None:
                self.worker_id = worker_id
                self.metadata = {"runner_id": worker_id}

        sessions = [
            GenerationSession(request_id=f"r{index}", prompt_ids=[1], max_new_tokens=1, max_len=8)
            for index in range(2)
        ]
        verifier = ConcurrentVerifier()
        engine = AsyncPipelineRuntimeEngine(
            candidate_strategy=ImmediateCandidateStrategy(),
            acceptance_policy=GreedyPrefixAcceptancePolicy(),
            scheduler=RoundRobinRequestScheduler(default_budget=DraftBudget(max_tokens=1)),
            verifier=verifier,
            proactive_policy=NoopProactive(),
            reconcile_policy=SLEDAsyncReconcilePolicy(),
            max_verify_workers=2,
        )

        engine.run(
            run_id="static-queue-concurrent",
            sessions=sessions,
            draft_runners={"edge-0": DummyRunner("edge-0"), "edge-1": DummyRunner("edge-1")},
            context=RuntimeContext(
                run_config={"method": "sled_async"},
                method_config={
                    "sled_static_queue_enabled": True,
                    "sled_batch_size": 1,
                    "sled_queue_pad_to_max_length": True,
                },
            ),
        )

        self.assertEqual(verifier.max_active, 2)

    def test_sled_online_queue_submits_before_all_drafts_finish(self) -> None:
        class SlowCandidateStrategy:
            def __init__(self) -> None:
                self.draft_end_by_request: dict[str, float] = {}

            def propose(
                self,
                session: GenerationSession,
                draft_runner: Any,
                budget: DraftBudget,
                context: RuntimeContext,
            ) -> CandidateProposal:
                del budget, context
                time.sleep(0.02)
                worker_id = str(getattr(draft_runner, "worker_id", "edge-0"))
                self.draft_end_by_request[str(session.request_id)] = time.perf_counter()
                return CandidateProposal(
                    proposal_id=f"proposal:{session.request_id}",
                    request_id=session.request_id,
                    worker_id=worker_id,
                    shape="linear",
                    tokens=[2],
                    draft_length=1,
                    metadata={
                        "prefix_ids": list(session.prefix_ids),
                        "allow_bonus": False,
                        "runner_id": worker_id,
                    },
                )

        class RecordingVerifier:
            def __init__(self) -> None:
                self.batch_sizes: list[int] = []
                self.start_times: list[float] = []

            def verify_batch(
                self,
                proposals: list[CandidateProposal],
                context: RuntimeContext | None = None,
            ) -> list[VerificationResult]:
                del context
                self.batch_sizes.append(len(proposals))
                self.start_times.append(time.perf_counter())
                time.sleep(0.04)
                return [
                    VerificationResult(
                        request_id=proposal.request_id,
                        proposal_id=proposal.proposal_id,
                        shape=proposal.shape,
                        accepted_prefix_len=0,
                        verified_tokens=[9],
                        bonus_token=None,
                        timing={"response_timing": {"batch_size": len(proposals)}},
                    )
                    for proposal in proposals
                ]

        class NoopProactive:
            def propose_proactive(
                self,
                session: GenerationSession,
                proposal: CandidateProposal,
                draft_runner: Any,
                context: RuntimeContext,
            ) -> None:
                del session, proposal, draft_runner, context
                return None

        class DummyRunner:
            worker_id = "edge-0"
            metadata = {"runner_id": "edge-0"}

        strategy = SlowCandidateStrategy()
        verifier = RecordingVerifier()
        proactive = NoopProactive()
        sessions = [
            GenerationSession(request_id=f"r{index}", prompt_ids=[1], max_new_tokens=1, max_len=8)
            for index in range(4)
        ]
        engine = AsyncPipelineRuntimeEngine(
            candidate_strategy=strategy,
            acceptance_policy=GreedyPrefixAcceptancePolicy(),
            scheduler=RoundRobinRequestScheduler(default_budget=DraftBudget(max_tokens=1)),
            verifier=verifier,
            proactive_policy=proactive,
            reconcile_policy=SLEDAsyncReconcilePolicy(),
            max_verify_workers=1,
        )

        result = engine.run(
            run_id="sled-online-queue-runtime",
            sessions=sessions,
            draft_runners={"edge-0": DummyRunner()},
            context=RuntimeContext(
                run_config={"method": "sled_async"},
                method_config={
                    "sled_static_queue_enabled": True,
                    "sled_online_queue_enabled": True,
                    "sled_batch_size": 2,
                    "sled_queue_pad_to_max_length": True,
                },
            ),
        )

        self.assertEqual(verifier.batch_sizes, [2, 2])
        self.assertLess(min(verifier.start_times), strategy.draft_end_by_request["r3"])
        queue_event = next(event for event in result.events.events if event.phase == "scheduler.sled_static_queue")
        self.assertTrue(queue_event.metadata["sled_online_queue"])
        self.assertEqual(queue_event.metadata["batch_count"], 2)

    def test_sled_online_queue_uses_multi_worker_draft_arrivals(self) -> None:
        class StaggeredCandidateStrategy:
            def __init__(self) -> None:
                self.draft_end_by_request: dict[str, float] = {}

            def propose(
                self,
                session: GenerationSession,
                draft_runner: Any,
                budget: DraftBudget,
                context: RuntimeContext,
            ) -> CandidateProposal:
                del budget, context
                worker_id = str(getattr(draft_runner, "worker_id", "edge-0"))
                if str(session.request_id) in {"r2", "r3"}:
                    time.sleep(0.06)
                else:
                    time.sleep(0.01)
                self.draft_end_by_request[str(session.request_id)] = time.perf_counter()
                return CandidateProposal(
                    proposal_id=f"proposal:{session.request_id}",
                    request_id=session.request_id,
                    worker_id=worker_id,
                    shape="linear",
                    tokens=[2],
                    draft_length=1,
                    metadata={
                        "prefix_ids": list(session.prefix_ids),
                        "allow_bonus": False,
                        "runner_id": worker_id,
                    },
                )

        class RecordingVerifier:
            def __init__(self) -> None:
                self.batch_sizes: list[int] = []
                self.start_times: list[float] = []

            def verify_batch(
                self,
                proposals: list[CandidateProposal],
                context: RuntimeContext | None = None,
            ) -> list[VerificationResult]:
                del context
                self.batch_sizes.append(len(proposals))
                self.start_times.append(time.perf_counter())
                time.sleep(0.02)
                return [
                    VerificationResult(
                        request_id=proposal.request_id,
                        proposal_id=proposal.proposal_id,
                        shape=proposal.shape,
                        accepted_prefix_len=0,
                        verified_tokens=[9],
                        bonus_token=None,
                        timing={"response_timing": {"batch_size": len(proposals)}},
                    )
                    for proposal in proposals
                ]

        class RecordingProactive:
            def __init__(self) -> None:
                self.call_times: list[float] = []

            def propose_proactive(
                self,
                session: GenerationSession,
                proposal: CandidateProposal,
                draft_runner: Any,
                context: RuntimeContext,
            ) -> None:
                del session, proposal, draft_runner, context
                self.call_times.append(time.perf_counter())
                return None

        class DummyRunner:
            def __init__(self, worker_id: str) -> None:
                self.worker_id = worker_id
                self.metadata = {"runner_id": worker_id}

        strategy = StaggeredCandidateStrategy()
        verifier = RecordingVerifier()
        proactive = RecordingProactive()
        sessions = [
            GenerationSession(request_id=f"r{index}", prompt_ids=[1], max_new_tokens=1, max_len=8)
            for index in range(4)
        ]
        engine = AsyncPipelineRuntimeEngine(
            candidate_strategy=strategy,
            acceptance_policy=GreedyPrefixAcceptancePolicy(),
            scheduler=RoundRobinRequestScheduler(default_budget=DraftBudget(max_tokens=1)),
            verifier=verifier,
            proactive_policy=proactive,
            reconcile_policy=SLEDAsyncReconcilePolicy(),
            max_verify_workers=1,
        )

        result = engine.run(
            run_id="sled-online-queue-multi-worker-runtime",
            sessions=sessions,
            draft_runners={f"edge-{index}": DummyRunner(f"edge-{index}") for index in range(4)},
            context=RuntimeContext(
                run_config={"method": "sled_async"},
                method_config={
                    "sled_static_queue_enabled": True,
                    "sled_online_queue_enabled": True,
                    "sled_online_queue_min_worker_count": 4,
                    "sled_online_queue_batch_size": 2,
                    "sled_batch_size": 8,
                    "sled_queue_pad_to_max_length": True,
                },
            ),
        )

        self.assertEqual(verifier.batch_sizes, [2, 2])
        self.assertLess(min(verifier.start_times), strategy.draft_end_by_request["r3"])
        queue_event = next(event for event in result.events.events if event.phase == "scheduler.sled_static_queue")
        self.assertTrue(queue_event.metadata["sled_online_queue"])
        self.assertEqual(queue_event.metadata["batch_count"], 2)
        draft_events = [event for event in result.events.events if event.phase == "draft.generate"]
        self.assertTrue(any(event.metadata.get("parallel_draft") for event in draft_events))

    def test_sled_online_queue_timeout_flushes_while_slow_drafts_continue(self) -> None:
        class StaggeredCandidateStrategy:
            def __init__(self) -> None:
                self.draft_end_by_request: dict[str, float] = {}

            def propose(
                self,
                session: GenerationSession,
                draft_runner: Any,
                budget: DraftBudget,
                context: RuntimeContext,
            ) -> CandidateProposal:
                del budget, context
                worker_id = str(getattr(draft_runner, "worker_id", "edge-0"))
                if str(session.request_id) in {"r2", "r3"}:
                    time.sleep(0.08)
                else:
                    time.sleep(0.005)
                self.draft_end_by_request[str(session.request_id)] = time.perf_counter()
                return CandidateProposal(
                    proposal_id=f"proposal:{session.request_id}",
                    request_id=session.request_id,
                    worker_id=worker_id,
                    shape="linear",
                    tokens=[2],
                    draft_length=1,
                    metadata={
                        "prefix_ids": list(session.prefix_ids),
                        "allow_bonus": False,
                        "runner_id": worker_id,
                    },
                )

        class RecordingVerifier:
            def __init__(self) -> None:
                self.batch_sizes: list[int] = []
                self.start_times: list[float] = []

            def verify_batch(
                self,
                proposals: list[CandidateProposal],
                context: RuntimeContext | None = None,
            ) -> list[VerificationResult]:
                del context
                self.batch_sizes.append(len(proposals))
                self.start_times.append(time.perf_counter())
                time.sleep(0.01)
                return [
                    VerificationResult(
                        request_id=proposal.request_id,
                        proposal_id=proposal.proposal_id,
                        shape=proposal.shape,
                        accepted_prefix_len=0,
                        verified_tokens=[9],
                        bonus_token=None,
                        timing={"response_timing": {"batch_size": len(proposals)}},
                    )
                    for proposal in proposals
                ]

        class RecordingProactive:
            def __init__(self) -> None:
                self.call_times: list[float] = []

            def propose_proactive(
                self,
                session: GenerationSession,
                proposal: CandidateProposal,
                draft_runner: Any,
                context: RuntimeContext,
            ) -> None:
                del session, proposal, draft_runner, context
                self.call_times.append(time.perf_counter())
                return None

        class DummyRunner:
            def __init__(self, worker_id: str) -> None:
                self.worker_id = worker_id
                self.metadata = {"runner_id": worker_id}

        strategy = StaggeredCandidateStrategy()
        verifier = RecordingVerifier()
        proactive = RecordingProactive()
        sessions = [
            GenerationSession(request_id=f"r{index}", prompt_ids=[1], max_new_tokens=1, max_len=8)
            for index in range(4)
        ]
        engine = AsyncPipelineRuntimeEngine(
            candidate_strategy=strategy,
            acceptance_policy=GreedyPrefixAcceptancePolicy(),
            scheduler=RoundRobinRequestScheduler(default_budget=DraftBudget(max_tokens=1)),
            verifier=verifier,
            proactive_policy=proactive,
            reconcile_policy=SLEDAsyncReconcilePolicy(),
            max_verify_workers=1,
        )

        result = engine.run(
            run_id="sled-online-queue-timeout-runtime",
            sessions=sessions,
            draft_runners={f"edge-{index}": DummyRunner(f"edge-{index}") for index in range(4)},
            context=RuntimeContext(
                run_config={"method": "sled_async"},
                method_config={
                    "sled_static_queue_enabled": True,
                    "sled_online_queue_enabled": True,
                    "sled_online_queue_min_worker_count": 4,
                    "sled_online_queue_batch_size": 4,
                    "sled_online_queue_max_wait_ms": 10.0,
                    "sled_batch_size": 8,
                    "sled_queue_pad_to_max_length": True,
                },
            ),
        )

        self.assertEqual(verifier.batch_sizes, [2, 2])
        self.assertLess(verifier.start_times[0], strategy.draft_end_by_request["r3"])
        self.assertLess(min(proactive.call_times), strategy.draft_end_by_request["r3"])
        queue_event = next(event for event in result.events.events if event.phase == "scheduler.sled_static_queue")
        batches = queue_event.metadata["batches"]
        self.assertEqual(batches[0]["metadata"]["dispatch_reason"], "timeout")
        self.assertTrue(queue_event.metadata["sled_online_queue"])
        self.assertTrue(queue_event.metadata["sled_online_queue_eager_proactive"])

    def test_poisson_arrivals_are_deterministic_and_summarized(self) -> None:
        config = PoissonArrivalConfig(
            device_count=3,
            arrival_rate_per_device_s=2.0,
            duration_s=1.0,
            seed=7,
            draft_length=2,
        )

        first = generate_poisson_arrivals(config)
        second = generate_poisson_arrivals(config)
        batches = StaticQueueBatchPlanner(batch_size=4, max_wait_ms=10.0).plan(first)
        summary = summarize_queue_batches(batches)

        self.assertEqual(first, second)
        self.assertEqual(summary["request_count"], len(first))
        self.assertGreaterEqual(summary["batch_count"], 0)
        self.assertIn("throughput_requests_per_s", summary)


if __name__ == "__main__":
    unittest.main()
