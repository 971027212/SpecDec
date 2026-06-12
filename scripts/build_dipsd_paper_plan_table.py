from __future__ import annotations

"""Build DiP-SD offline plan tables with the paper MILP backend.

The runtime can replay these entries through ``dip_sd.solver=offline_table`` so
the expensive MILP/Dinkelbach solve is kept outside the generation loop while
the online plan still follows the paper objective.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

from specplatform.config import load_config
from specplatform.methods.dip_sd.model import DiPSDModelConfig, DiPSDUserParams
from specplatform.methods.dip_sd.solver import DiPSDSolver


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a DiP-SD paper-MILP offline plan table.")
    parser.add_argument("--base-config", default="configs/four_method_compare_1xa100.yaml")
    parser.add_argument("--shape-source-table", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--cell-pairs", default=None, help="Comma-separated initial request-worker pairs, e.g. 8-4,8-8.")
    parser.add_argument(
        "--synthesize-grid",
        action="store_true",
        help="Synthesize shape keys from cell/request/remaining/prefix values instead of only replaying source keys.",
    )
    parser.add_argument(
        "--active-request-values",
        default=None,
        help="Comma-separated active request counts for --synthesize-grid. Defaults to 1..cell_requests.",
    )
    parser.add_argument("--max-new-values", default=None, help="Comma-separated max_new token values for synthesized keys.")
    parser.add_argument("--remaining-values", default=None, help="Comma-separated remaining-token values to keep.")
    parser.add_argument("--prefix-values", default=None, help="Comma-separated prefix bucket values to keep.")
    parser.add_argument("--max-entries", type=int, default=0)
    parser.add_argument("--max-requests", type=int, default=8)
    parser.add_argument("--solver-mode", default="paper_milp")
    parser.add_argument("--max-outer-iterations", type=int, default=3)
    parser.add_argument("--dinkelbach-max-iterations", type=int, default=8)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_config(args.base_config)
    source_table_path = Path(args.shape_source_table or _configured_table_path(config))
    source = _load_table(source_table_path)
    entries = source.get("entries") if isinstance(source.get("entries"), dict) else source
    if not isinstance(entries, dict):
        raise ValueError(f"Source table has no entries mapping: {source_table_path}")

    cell_pairs = _parse_pairs(args.cell_pairs)
    remaining_values = _parse_int_set(args.remaining_values)
    prefix_values = _parse_int_set(args.prefix_values)
    if args.synthesize_grid:
        selected = _synthesized_shapes(
            source_entries=entries,
            cell_pairs=cell_pairs,
            active_request_values=_parse_int_set(args.active_request_values),
            remaining_values=remaining_values,
            prefix_values=prefix_values,
            max_new_values=_parse_int_set(args.max_new_values),
            max_requests=int(args.max_requests),
        )
    else:
        selected = []
        for key in sorted(entries):
            parsed = _parse_shape_key(str(key))
            if parsed is None:
                continue
            if int(parsed["requests"]) > int(args.max_requests):
                continue
            if cell_pairs and (parsed.get("cell_requests"), parsed.get("cell_workers")) not in cell_pairs:
                continue
            if remaining_values and parsed.get("remaining") not in remaining_values:
                continue
            if prefix_values and parsed.get("prefix") not in prefix_values:
                continue
            selected.append((str(key), parsed))
            if args.max_entries > 0 and len(selected) >= args.max_entries:
                break
    if args.max_entries > 0:
        selected = selected[: int(args.max_entries)]

    dip = dict(config.get("dip_sd") or {})
    model_config = _model_config(dip)
    output_entries: dict[str, dict[str, Any]] = {}
    for index, (shape_key, shape) in enumerate(selected, start=1):
        start = perf_counter()
        entry = _solve_shape_entry(
            shape_key=shape_key,
            shape=shape,
            dip_config=dip,
            model_config=model_config,
            solver_mode=str(args.solver_mode),
            max_outer_iterations=int(args.max_outer_iterations),
            dinkelbach_max_iterations=int(args.dinkelbach_max_iterations),
        )
        entry["solver_wall_ms"] = round((perf_counter() - start) * 1000.0, 6)
        output_entries[shape_key] = entry
        print(
            "[paper-plan] {}/{} {} batches={} wall_ms={:.1f}".format(
                index,
                len(selected),
                shape_key,
                entry["solver_planned_batch_count"],
                entry["solver_wall_ms"],
            ),
            flush=True,
        )

    output = Path(args.output) if args.output else _default_output_path()
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "source": "dip_sd_paper_milp_offline_builder",
        "source_table": str(source_table_path),
        "base_config": str(Path(args.base_config)),
        "solver_mode": str(args.solver_mode),
        "shape_key_count": len(output_entries),
        "generated_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "entries": dict(sorted(output_entries.items())),
    }
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(f"output: {output}")
    print(f"shape_key_count: {len(output_entries)}")


def _configured_table_path(config: dict[str, Any]) -> str:
    dip = dict(config.get("dip_sd") or {})
    path = dip.get("offline_plan_table_file") or dip.get("offline_plan_table_path")
    if not path:
        raise ValueError("--shape-source-table is required when config has no dip_sd.offline_plan_table_file.")
    return str(path)


def _load_table(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _solve_shape_entry(
    *,
    shape_key: str,
    shape: dict[str, int],
    dip_config: dict[str, Any],
    model_config: DiPSDModelConfig,
    solver_mode: str,
    max_outer_iterations: int,
    dinkelbach_max_iterations: int,
) -> dict[str, Any]:
    request_count = int(shape["requests"])
    worker_count = max(1, int(shape["workers"]))
    request_order = [f"r{index}" for index in range(request_count)]
    worker_preferences = [index % worker_count for index in range(request_count)]
    users = [
        DiPSDUserParams(
            request_id=request_id,
            prefix_len=int(shape["prefix"]),
            acceptance=float(dip_config.get("alpha", 0.78) or 0.78),
            comm_latency_ms=float(dip_config.get("comm_latency_ms", 3.0) or 3.0),
            draft_c=float(dip_config.get("draft_c", 4.0305e-11) or 4.0305e-11),
            draft_beta=float(dip_config.get("draft_beta", 33.8151) or 33.8151),
            remaining_tokens=int(shape["remaining"]),
            worker_id=f"draft-worker-{worker_preferences[index]}",
        )
        for index, request_id in enumerate(request_order)
    ]
    solver = DiPSDSolver(
        max_draft_length=int(dip_config.get("max_draft_length", 4) or 4),
        initial_draft_length=int(dip_config.get("initial_draft_length", 4) or 4),
        min_batch_count=int(dip_config.get("min_batch_count", 2) or 2),
        max_batch_count=_optional_int(dip_config.get("max_batch_count")),
        max_outer_iterations=max(1, int(max_outer_iterations)),
        dinkelbach_max_iterations=max(1, int(dinkelbach_max_iterations)),
        solver_mode=solver_mode,
    )
    solution = solver.solve(users, model_config)
    request_index = {request_id: index for index, request_id in enumerate(request_order)}
    preferred_batches = [
        [request_index[request_id] for request_id in batch if request_id in request_index]
        for batch in solution.batches
    ]
    draft_lengths = [
        int(solution.draft_lengths[request_id])
        for request_id in request_order
    ]
    return {
        "key": shape_key,
        "source": "paper_milp_offline_builder",
        "request_order": request_order,
        "draft_lengths": draft_lengths,
        "preferred_batches": preferred_batches,
        "worker_preferences": worker_preferences,
        "solver_planned_batch_count": int(solution.batch_count),
        "requested_solver_mode": solver_mode,
        "solver_mode": solution.solver_mode,
        "solver_backend_name": solution.backend_name,
        "paper_solver_complete": bool(solution.paper_solver_complete),
        "estimated_pipeline_span_ms": solution.evaluation.pipeline_span_ms,
        "estimated_throughput_tokens_per_s": solution.evaluation.throughput_tokens_per_ms * 1000.0,
        "estimated_expected_tokens": solution.evaluation.expected_tokens,
        "estimated_verification_sum_ms": solution.evaluation.verification_sum_ms,
        "estimated_max_draft_verify_ms": solution.evaluation.max_draft_verify_ms,
        "paper_solution_trace": solution.to_trace_dict(),
    }


def _model_config(dip_config: dict[str, Any]) -> DiPSDModelConfig:
    base = DiPSDModelConfig()
    return DiPSDModelConfig(
        draft_blocks=int(dip_config.get("draft_blocks", base.draft_blocks) or base.draft_blocks),
        draft_hidden=int(dip_config.get("draft_hidden", base.draft_hidden) or base.draft_hidden),
        draft_ffn_hidden=int(dip_config.get("draft_ffn_hidden", base.draft_ffn_hidden) or base.draft_ffn_hidden),
        verify_blocks=int(dip_config.get("verify_blocks", base.verify_blocks) or base.verify_blocks),
        verify_hidden=int(dip_config.get("verify_hidden", base.verify_hidden) or base.verify_hidden),
        verify_ffn_hidden=int(dip_config.get("verify_ffn_hidden", base.verify_ffn_hidden) or base.verify_ffn_hidden),
        verify_c=float(dip_config.get("verify_c", base.verify_c) or base.verify_c),
        verify_beta=float(dip_config.get("verify_beta", base.verify_beta) or base.verify_beta),
        memory_cap_bytes=float(dip_config.get("memory_cap_bytes", base.memory_cap_bytes) or base.memory_cap_bytes),
    )


def _parse_shape_key(shape_key: str) -> dict[str, int] | None:
    parts: dict[str, int] = {}
    for raw_part in str(shape_key).split("|"):
        if "=" not in raw_part:
            continue
        key, value = raw_part.split("=", 1)
        normalized = key.strip()
        if normalized == "prefix<":
            normalized = "prefix"
        if value.startswith("="):
            value = value[1:]
        try:
            parts[normalized] = int(value)
        except ValueError:
            return None
    required = {"requests", "workers", "max_new", "remaining", "prefix"}
    if not required.issubset(parts):
        return None
    return parts


def _parse_pairs(raw: str | None) -> set[tuple[int | None, int | None]]:
    if not raw:
        return set()
    result: set[tuple[int | None, int | None]] = set()
    for part in str(raw).split(","):
        item = part.strip()
        if not item:
            continue
        left, sep, right = item.partition("-")
        if not sep:
            raise ValueError(f"Invalid --cell-pairs item: {item!r}")
        result.add((int(left), int(right)))
    return result


def _synthesized_shapes(
    *,
    source_entries: dict[str, Any],
    cell_pairs: set[tuple[int | None, int | None]],
    active_request_values: set[int],
    remaining_values: set[int],
    prefix_values: set[int],
    max_new_values: set[int],
    max_requests: int,
) -> list[tuple[str, dict[str, int]]]:
    source_shapes = [
        parsed
        for key in sorted(source_entries)
        if (parsed := _parse_shape_key(str(key))) is not None
    ]
    source_cells = {
        (int(shape.get("cell_requests", shape["requests"])), int(shape.get("cell_workers", shape["workers"])))
        for shape in source_shapes
        if int(shape["requests"]) <= max_requests
    }
    cells = sorted(cell_pairs or source_cells)
    if not cells:
        raise ValueError("--synthesize-grid needs --cell-pairs or a source table with cell-scoped keys.")
    source_remaining = {int(shape["remaining"]) for shape in source_shapes}
    source_prefix = {int(shape["prefix"]) for shape in source_shapes}
    source_max_new = {int(shape["max_new"]) for shape in source_shapes}
    remaining_choices = sorted(remaining_values or source_remaining)
    prefix_choices = sorted(prefix_values or source_prefix)
    max_new_choices = sorted(max_new_values or source_max_new)
    if not remaining_choices:
        raise ValueError("--synthesize-grid needs --remaining-values or source remaining-token keys.")
    if not prefix_choices:
        raise ValueError("--synthesize-grid needs --prefix-values or source prefix keys.")
    if not max_new_choices:
        raise ValueError("--synthesize-grid needs --max-new-values or source max_new keys.")

    selected: list[tuple[str, dict[str, int]]] = []
    seen: set[str] = set()
    for cell_requests, cell_workers in cells:
        cell_request_count = int(cell_requests or 0)
        worker_count = int(cell_workers or 0)
        if cell_request_count <= 0 or worker_count <= 0:
            continue
        if cell_request_count > max_requests:
            continue
        active_choices = sorted(active_request_values or set(range(1, cell_request_count + 1)))
        for active_requests in active_choices:
            if active_requests <= 0 or active_requests > cell_request_count or active_requests > max_requests:
                continue
            for max_new in max_new_choices:
                for remaining in remaining_choices:
                    for prefix in prefix_choices:
                        shape = {
                            "cell_requests": cell_request_count,
                            "cell_workers": worker_count,
                            "requests": int(active_requests),
                            "workers": worker_count,
                            "max_new": int(max_new),
                            "remaining": int(remaining),
                            "prefix": int(prefix),
                        }
                        key = _format_shape_key(shape)
                        if key in seen:
                            continue
                        seen.add(key)
                        selected.append((key, shape))
    return selected


def _format_shape_key(shape: dict[str, int]) -> str:
    return (
        f"cell_requests={int(shape['cell_requests'])}|"
        f"cell_workers={int(shape['cell_workers'])}|"
        f"requests={int(shape['requests'])}|"
        f"workers={int(shape['workers'])}|"
        f"max_new={int(shape['max_new'])}|"
        f"remaining={int(shape['remaining'])}|"
        f"prefix<={int(shape['prefix'])}"
    )


def _parse_int_set(raw: str | None) -> set[int]:
    if not raw:
        return set()
    return {int(part.strip()) for part in str(raw).split(",") if part.strip()}


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    parsed = int(value)
    return parsed if parsed > 0 else None


def _default_output_path() -> Path:
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    return Path("experiments/optimization_probe") / f"dip_paper_milp_plan_table_{stamp}" / "dip_sd_offline_plan_table.json"


if __name__ == "__main__":
    main()
