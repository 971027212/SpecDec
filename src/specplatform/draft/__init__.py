"""draft runner 出口。

draft 层只负责 draft model 的执行能力，不负责验证 proposal 或决定接受哪些 token。
"""

from specplatform.draft.registry import (
    DraftSpeedProfile,
    DraftWorker,
    DraftWorkerConfig,
    DraftWorkerRegistry,
    draft_worker_configs_from_settings,
)
from specplatform.draft.distribution import (
    FULL_VOCAB_FORMAT,
    SPARSE_NONZERO_FORMAT,
    draft_distribution_is_sparse_smaller,
    draft_distribution_metadata,
    normalize_draft_distribution_transport,
    sparse_draft_distribution_metadata,
    sparse_draft_distribution_payload,
)
from specplatform.draft.runner import DraftGeneration, GreedyDraftRunner, TopKTreeDraftRunner, TreeDraftGeneration

__all__ = [
    "DraftGeneration",
    "DraftSpeedProfile",
    "DraftWorker",
    "DraftWorkerConfig",
    "DraftWorkerRegistry",
    "FULL_VOCAB_FORMAT",
    "GreedyDraftRunner",
    "SPARSE_NONZERO_FORMAT",
    "TopKTreeDraftRunner",
    "TreeDraftGeneration",
    "draft_distribution_is_sparse_smaller",
    "draft_distribution_metadata",
    "draft_worker_configs_from_settings",
    "normalize_draft_distribution_transport",
    "sparse_draft_distribution_metadata",
    "sparse_draft_distribution_payload",
]
