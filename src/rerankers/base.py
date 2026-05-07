import math
from typing import TYPE_CHECKING, List

from src.config import ConfigNode, coerce_to_float

if TYPE_CHECKING:
    from src.strategies import QueryContext


class BaseReranker:
    def __init__(self, cfg):
        self.cfg = cfg if isinstance(cfg, ConfigNode) else ConfigNode(cfg)
        reranker_cfg = self.cfg.get("reranker", ConfigNode())
        self.expand_ratio = coerce_to_float(
            reranker_cfg.get("expand_ratio", 1.5),
            1.5,
            "reranker.expand_ratio",
        )
        if self.expand_ratio < 1.0:
            raise ValueError("reranker.expand_ratio must be >= 1.0")

    def shortlist_budget(self, ctx: "QueryContext") -> int:
        budget = min(ctx.budget, len(ctx.unlabeled_indices))
        expanded_budget = int(math.ceil(self.expand_ratio * budget))
        return min(len(ctx.unlabeled_indices), max(budget, expanded_budget))

    def rerank(self, ctx: "QueryContext", selected_indices: List[int]) -> List[int]:
        reranked = list(self._rerank(ctx, selected_indices))
        budget = min(int(getattr(ctx, "query_budget", ctx.budget)), len(reranked))
        return reranked[:budget]

    def update_memory(self, ctx: "QueryContext", selected_indices: List[int]) -> None:
        return None

    def state_dict(self) -> dict:
        return {}

    def load_state_dict(self, state: dict) -> None:
        return None

    def _rerank(self, ctx: "QueryContext", selected_indices: List[int]) -> List[int]:
        raise NotImplementedError
