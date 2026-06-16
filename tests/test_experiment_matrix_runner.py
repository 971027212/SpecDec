"""Experiment matrix runner helper tests for the public method surface."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import ModuleType


def _load_matrix_module() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "scripts" / "run_experiment_matrix.py"
    spec = importlib.util.spec_from_file_location("experiment_matrix_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Failed to load run_experiment_matrix.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[str(spec.name)] = module
    spec.loader.exec_module(module)
    return module


class ExperimentMatrixRunnerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runner = _load_matrix_module()

    def test_default_base_config_is_public_method_config(self) -> None:
        args = self.runner.build_parser().parse_args([])
        self.assertEqual(args.base_config, "configs/four_method_compare_1xa100.yaml")
        self.assertEqual(args.methods, "target_only,specedge_pipeline,sled_async,dip_sd")

    def test_matrix_rejects_old_public_methods(self) -> None:
        self.runner._validate_public_methods(["target_only", "classic_spec"])
        with self.assertRaisesRegex(ValueError, "linear.*tree.*public method"):
            self.runner._validate_public_methods(["target_only", "linear", "tree"])

    def test_network_depth_pairs_keep_official_settings_paired(self) -> None:
        args = self.runner.build_parser().parse_args(
            [
                "--network-depth-pairs",
                "rtt15:7,rtt40:5,rtt50:4",
                "--max-new-token-counts",
                "128,256",
            ]
        )

        values = self.runner._depth_max_network_values(args)

        self.assertEqual(
            values,
            [
                (7, 128, "rtt15"),
                (7, 256, "rtt15"),
                (5, 128, "rtt40"),
                (5, 256, "rtt40"),
                (4, 128, "rtt50"),
                (4, 256, "rtt50"),
            ],
        )

    def test_network_depth_pairs_reject_unknown_profiles(self) -> None:
        with self.assertRaisesRegex(ValueError, "Unknown network profile"):
            self.runner._network_depth_pairs("internet:7")

    def test_tree_budget_sweep_values_are_written_to_matrix_config(self) -> None:
        self.assertEqual(self.runner._optional_int_values("locked,4,8"), [None, 4, 8])

        config = self.runner._matrix_config(
            {
                "run": {},
                "data": {},
                "draft": {},
                "tree": {"max_depth": 8, "branch_width": 8, "max_budget": 20},
                "pipeline": {},
            },
            run_id="probe",
            run_output=Path("/tmp/probe"),
            request_count=1,
            worker_count=2,
            worker_mode="shared",
            worker_speed_profile="homogeneous",
            depth=3,
            tree_branch_width=4,
            tree_max_budget=6,
            network_profile_name="rtt15",
            methods=["target_only", "specedge_pipeline"],
            plot_formats="png",
            disable_plots=True,
            target_linear_verify_backend="prefix",
            target_linear_batch_session_max_group_size=2,
            target_tree_verify_mode="batch",
        )

        self.assertEqual(config["tree"]["max_depth"], 3)
        self.assertEqual(config["tree"]["branch_width"], 4)
        self.assertEqual(config["tree"]["max_budget"], 6)
        self.assertEqual(config["target"]["linear_verify_backend"], "prefix")
        self.assertEqual(config["target"]["linear_batch_session_max_group_size"], 2)
        self.assertEqual(config["target"]["tree_verify_mode"], "batch")
        self.assertEqual(
            self.runner._configured_tree_value(config, "max_budget", requested_value=None),
            6,
        )

    def test_classic_spec_matrix_uses_sampling_target_only_baseline(self) -> None:
        config = self.runner._matrix_config(
            {
                "run": {},
                "data": {},
                "draft": {},
                "target": {"target_only_baseline": "greedy_next_token_loop"},
                "generation": {"max_new_tokens": 16},
                "classic_spec": {
                    "decoding": {
                        "mode": "sampling",
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": 64,
                    }
                },
                "tree": {},
                "pipeline": {},
            },
            run_id="classic-probe",
            run_output=Path("/tmp/classic-probe"),
            request_count=2,
            worker_count=2,
            worker_mode="shared",
            worker_speed_profile="homogeneous",
            depth=None,
            network_profile_name="observe",
            methods=["target_only", "classic_spec"],
            plot_formats="png",
            disable_plots=True,
        )

        self.assertEqual(config["target"]["target_only_baseline"], "target_only_sampling")
        self.assertEqual(
            config["generation"]["decoding"],
            {"mode": "sampling", "temperature": 1.0, "top_p": 1.0, "top_k": 64},
        )

    def test_sled_queue_overrides_force_online_queue_settings(self) -> None:
        args = self.runner.build_parser().parse_args(
            [
                "--sled-online-queue",
                "--sled-online-queue-min-request-count",
                "2",
                "--sled-online-queue-min-worker-count",
                "1",
                "--sled-online-queue-max-worker-count",
                "0",
                "--sled-online-queue-batch-size",
                "4",
                "--sled-online-queue-max-wait-ms",
                "25",
                "--sled-static-queue-max-wait-ms",
                "25",
                "--sled-confidence-threshold",
                "0.35",
                "--sled-max-speculation-tokens",
                "4",
            ]
        )
        config = {
            "sled": {
                "confidence_threshold": 0.6,
                "adaptive_confidence_threshold": {"enabled": True, "threshold": 0.6},
                "max_speculation_tokens": 8,
                "adaptive_max_speculation": {"enabled": True, "tokens": 8},
                "static_queue": {"enabled": False},
                "online_queue": {"enabled": False, "max_worker_count": 1},
            }
        }

        self.runner._apply_sled_queue_overrides(config, self.runner._sled_queue_overrides(args))

        self.assertTrue(config["sled"]["static_queue"]["enabled"])
        self.assertTrue(config["sled"]["online_queue"]["enabled"])
        self.assertEqual(config["sled"]["online_queue"]["min_request_count"], 2)
        self.assertEqual(config["sled"]["online_queue"]["min_worker_count"], 1)
        self.assertEqual(config["sled"]["online_queue"]["max_worker_count"], 0)
        self.assertEqual(config["sled"]["online_queue"]["batch_size"], 4)
        self.assertEqual(config["sled"]["online_queue"]["max_wait_ms"], 25.0)
        self.assertEqual(config["sled"]["static_queue"]["max_wait_ms"], 25.0)
        self.assertEqual(config["sled"]["confidence_threshold"], 0.35)
        self.assertEqual(config["sled"]["adaptive_confidence_threshold"]["threshold"], 0.35)
        self.assertEqual(config["sled"]["max_speculation_tokens"], 4)
        self.assertEqual(config["sled"]["adaptive_max_speculation"]["tokens"], 4)

    def test_dip_sd_paper_overrides_force_online_paper_solver_settings(self) -> None:
        args = self.runner.build_parser().parse_args(
            [
                "--dip-sd-paper-settings",
                "--dip-sd-solver",
                "paper_milp",
                "--dip-sd-online-solver",
                "--dip-sd-max-draft-length",
                "15",
                "--dip-sd-initial-draft-length",
                "7",
                "--dip-sd-min-draft-length",
                "1",
                "--dip-sd-min-batch-count",
                "1",
                "--dip-sd-max-batch-count",
                "0",
                "--dip-sd-alpha",
                "0.78",
                "--dip-sd-comm-latency-ms",
                "3",
            ]
        )
        config = {
            "dip_sd": {
                "solver": "offline_table",
                "no_online_solver": True,
                "offline_plan_table_prefer": True,
                "offline_plan_table_file": "/tmp/old-table.json",
                "max_draft_length": 4,
                "min_batch_count": 2,
            }
        }

        self.runner._apply_dip_sd_overrides(config, self.runner._dip_sd_overrides(args))

        dip_sd = config["dip_sd"]
        self.assertEqual(dip_sd["solver"], "paper_milp")
        self.assertFalse(dip_sd["no_online_solver"])
        self.assertFalse(dip_sd["offline_plan_table_prefer"])
        self.assertNotIn("offline_plan_table_file", dip_sd)
        self.assertEqual(dip_sd["no_online_solver_fallback"], "error")
        self.assertEqual(dip_sd["max_draft_length"], 15)
        self.assertEqual(dip_sd["initial_draft_length"], 7)
        self.assertEqual(dip_sd["min_draft_length"], 1)
        self.assertEqual(dip_sd["min_batch_count"], 1)
        self.assertEqual(dip_sd["max_batch_count"], 0)
        self.assertEqual(dip_sd["alpha"], 0.78)
        self.assertEqual(dip_sd["comm_latency_ms"], 3.0)

    def test_comparison_rows_use_four_method_names(self) -> None:
        rows = [
            _row("run-a", "target_only", 100.0),
            _row("run-a", "specedge_pipeline", 80.0),
            _row("run-a", "sled_async", 70.0),
            _row("run-a", "dip_sd", 75.0),
        ]

        comparison = self.runner._comparison_rows(rows)[0]

        self.assertEqual(comparison["target_only_effective_total_ms"], 100.0)
        self.assertEqual(comparison["sled_async_effective_total_ms"], 70.0)
        self.assertEqual(comparison["best_method"], "sled_async")
        self.assertEqual(comparison["best_speculative_method"], "sled_async")
        self.assertEqual(comparison["specedge_pipeline_speedup_vs_target_only"], 1.25)
        self.assertEqual(comparison["target_only_mean_e2e_latency_per_request_ms"], 100.0)
        self.assertEqual(comparison["sled_async_mean_e2e_latency_per_request_ms"], 70.0)
        self.assertEqual(comparison["sled_async_inter_token_latency_proxy_ms"], 7.0)
        self.assertNotIn("tree_stop_wait_effective_total_ms", comparison)
        self.assertNotIn("sled_effective_total_ms", comparison)

    def test_summary_mismatch_uses_correctness_gate_before_legacy_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_output = Path(tmp)
            (run_output / "combined_summary.json").write_text(
                json.dumps(
                    {
                        "matches_target_only": {"sled_async": False},
                        "correctness_evaluation": {
                            "sled_async": {
                                "correctness_gate_passed": True,
                                "legacy_matches_target_only": False,
                            }
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            self.assertFalse(self.runner._summary_has_mismatch(run_output))

            (run_output / "combined_summary.json").write_text(
                json.dumps(
                    {
                        "matches_target_only": {"sled_async": True},
                        "correctness_evaluation": {
                            "sled_async": {
                                "correctness_gate_passed": False,
                                "legacy_matches_target_only": True,
                            }
                        },
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            self.assertTrue(self.runner._summary_has_mismatch(run_output))

    def test_matrix_outputs_are_four_method_focused(self) -> None:
        rows = [
            _row("run-a", "target_only", 100.0),
            _row("run-a", "specedge_pipeline", 80.0),
            _row("run-a", "sled_async", 70.0),
            _row("run-a", "dip_sd", 75.0),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            self.runner._write_matrix_outputs(rows, output_dir)

            comparison_csv = (output_dir / "matrix_comparison.csv").read_text(encoding="utf-8")
            aggregate_csv = (output_dir / "matrix_method_aggregate.csv").read_text(encoding="utf-8")
            report = (output_dir / "matrix_report.md").read_text(encoding="utf-8")

            self.assertIn("sled_async_effective_total_ms", comparison_csv)
            self.assertIn("mean_speedup_vs_target_only", aggregate_csv)
            self.assertIn("mean_e2e_latency_per_request_ms", aggregate_csv)
            self.assertIn("mean_sled_online_queue_batch_count", aggregate_csv)
            self.assertIn("inter_token_latency_proxy_ms", comparison_csv)
            self.assertIn("Top Speedup Cells", report)
            self.assertIn("#### sled_async", report)
            self.assertNotIn("tree_stop_wait", comparison_csv + aggregate_csv + report)

    def test_matrix_dip_sd_offline_plan_table_merges_run_tables(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            _write_dip_table(
                output_dir / "runs" / "rc1_dw1" / "dip_sd" / "dip_sd_offline_plan_table.json",
                plan_event_count=2,
                entries={
                    "requests=1|workers=1|max_new=16|remaining=8|prefix<=32": {
                        "draft_lengths": [2],
                        "preferred_batches": [[0]],
                        "estimated_throughput_tokens_per_s": 10.0,
                        "observed_round_ids": [1],
                    }
                },
            )
            _write_dip_table(
                output_dir / "runs" / "rc1_dw1_retry" / "dip_sd" / "dip_sd_offline_plan_table.json",
                plan_event_count=3,
                entries={
                    "requests=1|workers=1|max_new=16|remaining=8|prefix<=32": {
                        "draft_lengths": [3],
                        "preferred_batches": [[0]],
                        "estimated_throughput_tokens_per_s": 12.0,
                        "observed_round_ids": [2],
                    },
                    "requests=2|workers=2|max_new=16|remaining=8|prefix<=32": {
                        "draft_lengths": [2, 2],
                        "preferred_batches": [[0, 1]],
                        "paper_solver_complete": True,
                    },
                },
            )

            path = self.runner._write_dip_sd_matrix_offline_plan_table(output_dir)

            self.assertEqual(path, output_dir / "matrix_dip_sd_offline_plan_table.json")
            merged = self.runner.json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(merged["plan_event_count"], 5)
            self.assertEqual(merged["shape_key_count"], 2)
            entry = merged["entries"]["requests=1|workers=1|max_new=16|remaining=8|prefix<=32"]
            self.assertEqual(entry["draft_lengths"], [3])
            self.assertEqual(entry["observed_round_ids"], [1, 2])
            self.assertEqual(entry["source_run_ids"], ["rc1_dw1", "rc1_dw1_retry"])

    def test_matrix_plots_are_optional_and_nonempty_when_matplotlib_exists(self) -> None:
        try:
            import matplotlib  # noqa: F401
        except Exception:
            self.skipTest("matplotlib not installed")
        rows = [
            _row("run-a", "target_only", 100.0),
            _row("run-a", "specedge_pipeline", 80.0),
            _row("run-a", "sled_async", 70.0),
            _row("run-a", "dip_sd", 75.0),
            _row("run-b", "target_only", 120.0, request_count=2),
            _row("run-b", "specedge_pipeline", 95.0, request_count=2),
            _row("run-b", "sled_async", 90.0, request_count=2),
            _row("run-b", "dip_sd", 85.0, request_count=2),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            output_dir = Path(tmp)
            written = self.runner._write_matrix_plots(rows, output_dir, formats=("png",))

            self.assertEqual(tuple(written), self.runner.MATRIX_COMPARISON_PLOT_NAMES)
            self.assertIn("matrix_speedup_vs_target_only", written)
            self.assertNotIn("matrix_speedup_vs_tree_stop_wait", written)
            for paths in written.values():
                for path in paths:
                    self.assertGreater(Path(path).stat().st_size, 0)

    def test_export_result_bundle_copies_summaries_and_plots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_dir = root / "matrix-run"
            output_dir.mkdir()
            (output_dir / "matrix_summary.csv").write_text("method,total\n", encoding="utf-8")
            (output_dir / "matrix_report.md").write_text("# report\n", encoding="utf-8")
            plot_dir = output_dir / "plots"
            plot_dir.mkdir()
            (plot_dir / "matrix_runtime_by_method.png").write_bytes(b"plot")
            method_dir = output_dir / "runs" / "rc1" / "specedge_pipeline"
            (method_dir / "plots").mkdir(parents=True)
            (method_dir / "phase_summary.csv").write_text("phase,total\n", encoding="utf-8")
            (method_dir / "plots" / "worker_batch_lanes.png").write_bytes(b"lanes")
            dip_dir = output_dir / "runs" / "rc1" / "dip_sd"
            dip_dir.mkdir(parents=True)
            (dip_dir / "dip_sd_solver_trace.json").write_text("{}\n", encoding="utf-8")
            (dip_dir / "dip_sd_offline_plan_table.json").write_text("{}\n", encoding="utf-8")
            (dip_dir / "dip_sd_stage_plan.csv").write_text("stage_index\n", encoding="utf-8")
            (dip_dir / "pipeline_stage_timeline.csv").write_text("phase\n", encoding="utf-8")

            export_dir = self.runner._export_result_bundle(output_dir, root / "specdec_results")

            self.assertTrue((export_dir / "matrix_summary.csv").exists())
            self.assertTrue((export_dir / "matrix_report.md").exists())
            self.assertTrue((export_dir / "plots" / "matrix_runtime_by_method.png").exists())
            self.assertTrue((export_dir / "runs" / "rc1" / "specedge_pipeline" / "phase_summary.csv").exists())
            self.assertTrue((export_dir / "runs" / "rc1" / "dip_sd" / "dip_sd_solver_trace.json").exists())

    def test_result_zip_includes_method_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output_dir = root / "matrix-run"
            method_dir = output_dir / "runs" / "rc1" / "sled_async"
            method_dir.mkdir(parents=True)
            (output_dir / "matrix_summary.csv").write_text("method,total\n", encoding="utf-8")
            (method_dir / "phase_summary.csv").write_text("phase,total\n", encoding="utf-8")

            zip_path = self.runner._write_result_zip_bundle(output_dir, root / "transfer")

            with zipfile.ZipFile(zip_path) as archive:
                names = set(archive.namelist())
            self.assertIn("matrix-run/matrix_summary.csv", names)
            self.assertIn("matrix-run/runs/rc1/sled_async/phase_summary.csv", names)


def _row(
    run_id: str,
    method: str,
    runtime_ms: float,
    *,
    request_count: int = 1,
    depth: int = 4,
) -> dict[str, object]:
    if method == "target_only":
        phase_values = {
            "scheduler": 0.0,
            "draft": 0.0,
            "verify": 0.0,
            "accept": 0.0,
            "session": 0.0,
            "runtime": runtime_ms,
            "other": 0.0,
        }
    else:
        phase_values = {
            "scheduler": runtime_ms * 0.02,
            "draft": runtime_ms * 0.55,
            "verify": runtime_ms * 0.35,
            "accept": runtime_ms * 0.02,
            "session": runtime_ms * 0.01,
            "runtime": runtime_ms * 0.05,
            "other": 0.0,
        }
    phase_total = sum(phase_values.values())
    output_token_count = 10
    row: dict[str, object] = {
        "run_id": run_id,
        "method": method,
        "request_count": request_count,
        "draft_worker_count": 8,
        "draft_worker_mode": "explicit",
        "worker_speed_profile": "homogeneous",
        "draft_worker_model_mode": "multi_model",
        "draft_worker_model_id_count": 2,
        "draft_worker_device_count": 8,
        "draft_worker_devices": "cuda:0;cuda:1",
        "draft_worker_device_set": "cuda:0;cuda:1",
        "draft_worker_backend_set": "qwen3_graph",
        "draft_worker_draft_type_set": "both",
        "depth": depth,
        "max_new_tokens": 16,
        "network_profile": "observe",
        "output_token_count": output_token_count,
        "effective_total_ms": runtime_ms,
        "completed_request_count": request_count,
        "mean_e2e_latency_per_request_ms": runtime_ms,
        "max_e2e_latency_per_request_ms": runtime_ms,
        "min_e2e_latency_per_request_ms": runtime_ms,
        "wall_time_per_request_proxy_ms": runtime_ms / request_count,
        "inter_token_latency_proxy_ms": runtime_ms / output_token_count,
        "runtime_round_total_ms": runtime_ms,
        "server_idle_gap_ms": runtime_ms / 10,
        "setup_load_draft_model_ms": 20.0,
        "setup_warm_draft_workers_ms": 15.0,
        "setup_warm_draft_worker_event_count": 1,
        "setup_total_ms": 35.0,
        "matches_target_only": True,
        "correctness_gate_passed": True,
        "correctness_gate": "strict_token_match" if method != "target_only" else "baseline",
        "avg_verify_batch_size": 8 if method != "target_only" else 1,
        "main_target_forward_call_count": 10 if method != "target_only" else 128,
        "raw_target_forward_call_count": 10 if method != "target_only" else 128,
        "overlap_ratio": 0.9 if method in {"specedge_pipeline", "sled_async"} else None,
        "sled_static_queue_batch_count": 2 if method == "sled_async" else 0,
        "sled_online_queue_batch_count": 2 if method == "sled_async" else 0,
        "sled_queue_batch_full_count": 1 if method == "sled_async" else 0,
        "sled_queue_timeout_batch_count": 0,
        "sled_queue_final_flush_batch_count": 1 if method == "sled_async" else 0,
        "sled_static_queue_padding_token_count": 0,
        "sled_static_queue_token_slots": 0,
        "sled_static_queue_max_wait_ms": 25.0 if method == "sled_async" else 0.0,
        "reproduction_reference_scope": f"{method} scope",
        "reproduction_execution_mode": "target_only_http" if method == "target_only" else "async_pipeline",
        "reproduction_implemented": "core feature",
        "reproduction_implemented_count": 1,
        "reproduction_partial_or_missing": "",
        "reproduction_partial_or_missing_count": 0,
        "reproduction_not_counted_as_original": "",
        "reproduction_not_original_count": 0,
        "reproduction_scheduler_method_family": method if method in {"dip_sd", "sled_async"} else None,
        "phase_leaf_total_ms": phase_total,
        "phase_busy_over_wall_ratio": phase_total / runtime_ms if runtime_ms > 0 else None,
    }
    for category, value in phase_values.items():
        row[f"phase_{category}_ms"] = value
        row[f"phase_{category}_pct_of_leaf"] = value / phase_total if phase_total > 0 else None
    return row


def _write_dip_table(path: Path, *, plan_event_count: int, entries: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        ExperimentMatrixRunnerTest.runner.json.dumps(
            {
                "version": 1,
                "source": "test",
                "plan_event_count": plan_event_count,
                "shape_key_count": len(entries),
                "entries": entries,
            }
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    unittest.main()
