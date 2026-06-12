"""Four-method smoke runner helper tests."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace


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
            ["target_only", "specedge_pipeline", "sled_async", "dip_sd"]
        )
        with self.assertRaisesRegex(ValueError, "linear.*tree_stop_wait.*public method"):
            self.runner._validate_public_methods(["linear", "tree_stop_wait"])

    def test_default_methods_are_public_method_surface(self) -> None:
        settings = self.runner._settings(SimpleNamespace(**_empty_args()), {})
        self.assertEqual(settings["methods"], list(self.runner.FOUR_METHODS))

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
        self.assertEqual(policy.__class__.__name__, "SamplingPrefixAcceptancePolicy")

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


if __name__ == "__main__":
    unittest.main()
