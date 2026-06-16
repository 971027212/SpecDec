from __future__ import annotations

"""Composable method and component registry.

The registry records which draft, verification, scheduling, acceptance, and
runtime components make up a public method.  It is intentionally descriptive:
runtime construction still happens at the runner boundary so existing
algorithms do not need to move during the first refactor step.
"""

from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class ComponentSpec:
    """Named component that can be reused by one or more method recipes."""

    name: str
    kind: str
    description: str = ""


@dataclass(frozen=True)
class MethodRecipe:
    """Public method assembled from reusable component names."""

    name: str
    runtime: str
    draft_strategy: str | None = None
    verify_strategy: str | None = None
    scheduler_strategy: str | None = None
    acceptance_policy: str | None = None
    proactive_strategy: str | None = None
    reconcile_strategy: str | None = None
    config_prefix: str | None = None
    platform_capabilities: tuple[str, ...] = ()
    warmup_draft_types: tuple[str, ...] = ()
    is_public: bool = True
    is_default: bool = False
    is_speculative: bool = True
    description: str = ""


@dataclass
class ComponentRegistry:
    """Registry for reusable components and public method recipes."""

    components: dict[str, dict[str, ComponentSpec]] = field(default_factory=dict)
    recipes: dict[str, MethodRecipe] = field(default_factory=dict)

    def register_component(self, spec: ComponentSpec) -> ComponentSpec:
        self.components.setdefault(spec.kind, {})[spec.name] = spec
        return spec

    def register_recipe(self, recipe: MethodRecipe) -> MethodRecipe:
        self.recipes[recipe.name] = recipe
        return recipe

    def get_recipe(self, name: str) -> MethodRecipe:
        try:
            return self.recipes[name]
        except KeyError as exc:
            raise KeyError(f"Unknown method recipe: {name}") from exc

    def public_method_names(self) -> tuple[str, ...]:
        return tuple(recipe.name for recipe in self.recipes.values() if recipe.is_public)

    def default_method_names(self) -> tuple[str, ...]:
        return tuple(recipe.name for recipe in self.recipes.values() if recipe.is_public and recipe.is_default)

    def speculative_method_names(self) -> tuple[str, ...]:
        return tuple(recipe.name for recipe in self.recipes.values() if recipe.is_public and recipe.is_speculative)

    def method_names_with_platform_capability(self, capability: str) -> tuple[str, ...]:
        capability_name = str(capability)
        return tuple(
            recipe.name
            for recipe in self.recipes.values()
            if capability_name in recipe.platform_capabilities
        )

    def config_prefixes_with_platform_capability(self, capability: str) -> tuple[str, ...]:
        capability_name = str(capability)
        prefixes: list[str] = []
        for recipe in self.recipes.values():
            if capability_name not in recipe.platform_capabilities or recipe.config_prefix is None:
                continue
            if recipe.config_prefix not in prefixes:
                prefixes.append(recipe.config_prefix)
        return tuple(prefixes)

    def methods_require_platform_capability(self, methods: Iterable[str], capability: str) -> bool:
        capability_name = str(capability)
        for method in methods:
            recipe = self.get_recipe(str(method))
            if capability_name in recipe.platform_capabilities:
                return True
        return False

    def warmup_draft_types_for(self, methods: Iterable[str]) -> tuple[str, ...]:
        draft_types: list[str] = []
        for method in methods:
            recipe = self.get_recipe(str(method))
            for draft_type in recipe.warmup_draft_types:
                if draft_type not in draft_types:
                    draft_types.append(draft_type)
        return tuple(draft_types)


def build_default_method_registry() -> ComponentRegistry:
    registry = ComponentRegistry()
    for kind, names in {
        "runtime": (
            "target_only",
            "sync",
            "async_overlap",
            "distributed_stage",
        ),
        "draft_strategy": (
            "linear_greedy",
            "classic_spec_sample",
            "confidence_linear",
            "specedge_tree",
        ),
        "verify_strategy": (
            "target_greedy",
            "linear_batch",
            "tree_batch",
        ),
        "scheduler_strategy": (
            "none",
            "round_robin",
            "tree_budget",
            "sled_static_queue",
            "dip_sd_stage",
        ),
        "acceptance_policy": (
            "greedy_prefix",
            "sampling_prefix",
            "tree_accept",
        ),
        "proactive_strategy": (
            "none",
            "confidence_tail",
            "specedge_tree",
        ),
        "reconcile_strategy": (
            "none",
            "prefix_reuse",
            "tree_reconcile",
        ),
        "platform_capability": (
            "standard_verify_request_builder",
            "target_only_sampling_baseline",
            "sparse_q_binary_transport",
            "tensor_native_sampling_verify",
            "target_session_kv_verify",
            "multi_request_batch_verify",
            "linear_lazy_reject_early_stop",
            "compact_verify_payloads",
            "typed_array_low_copy_payload",
        ),
    }.items():
        for name in names:
            registry.register_component(ComponentSpec(name=name, kind=kind))

    registry.register_recipe(
        MethodRecipe(
            name="target_only",
            runtime="target_only",
            verify_strategy="target_greedy",
            scheduler_strategy="none",
            acceptance_policy=None,
            config_prefix="target",
            warmup_draft_types=(),
            is_default=True,
            is_speculative=False,
            description="Autoregressive target-model baseline.",
        )
    )
    registry.register_recipe(
        MethodRecipe(
            name="specedge_pipeline",
            runtime="async_overlap",
            draft_strategy="specedge_tree",
            verify_strategy="tree_batch",
            scheduler_strategy="tree_budget",
            acceptance_policy="tree_accept",
            proactive_strategy="specedge_tree",
            reconcile_strategy="tree_reconcile",
            config_prefix="specedge",
            platform_capabilities=(
                "standard_verify_request_builder",
                "target_session_kv_verify",
                "multi_request_batch_verify",
                "compact_verify_payloads",
                "typed_array_low_copy_payload",
            ),
            warmup_draft_types=("tree",),
            is_default=True,
            description="SpecEdge tree draft with asynchronous target verification.",
        )
    )
    registry.register_recipe(
        MethodRecipe(
            name="sled_async",
            runtime="async_overlap",
            draft_strategy="confidence_linear",
            verify_strategy="linear_batch",
            scheduler_strategy="sled_static_queue",
            acceptance_policy="greedy_prefix",
            proactive_strategy="confidence_tail",
            reconcile_strategy="prefix_reuse",
            config_prefix="sled",
            platform_capabilities=(
                "standard_verify_request_builder",
                "target_session_kv_verify",
                "multi_request_batch_verify",
                "linear_lazy_reject_early_stop",
                "compact_verify_payloads",
                "typed_array_low_copy_payload",
            ),
            warmup_draft_types=("greedy",),
            is_default=True,
            description="SLED edge draft streams with server-side linear batch verification.",
        )
    )
    registry.register_recipe(
        MethodRecipe(
            name="dip_sd",
            runtime="distributed_stage",
            draft_strategy="linear_greedy",
            verify_strategy="linear_batch",
            scheduler_strategy="dip_sd_stage",
            acceptance_policy="greedy_prefix",
            config_prefix="dip_sd",
            platform_capabilities=(
                "standard_verify_request_builder",
                "target_session_kv_verify",
                "multi_request_batch_verify",
                "linear_lazy_reject_early_stop",
                "compact_verify_payloads",
                "typed_array_low_copy_payload",
            ),
            warmup_draft_types=("greedy",),
            is_default=True,
            description="DiP-SD distributed draft stages with central target verification.",
        )
    )
    registry.register_recipe(
        MethodRecipe(
            name="classic_spec",
            runtime="sync",
            draft_strategy="classic_spec_sample",
            verify_strategy="linear_batch",
            scheduler_strategy="round_robin",
            acceptance_policy="sampling_prefix",
            config_prefix="classic_spec",
            platform_capabilities=(
                "standard_verify_request_builder",
                "target_only_sampling_baseline",
                "sparse_q_binary_transport",
                "tensor_native_sampling_verify",
                "target_session_kv_verify",
                "multi_request_batch_verify",
                "linear_lazy_reject_early_stop",
                "compact_verify_payloads",
                "typed_array_low_copy_payload",
            ),
            warmup_draft_types=("greedy",),
            is_default=False,
            description="Classic linear speculative decoding recipe.",
        )
    )
    return registry


DEFAULT_METHOD_REGISTRY = build_default_method_registry()
