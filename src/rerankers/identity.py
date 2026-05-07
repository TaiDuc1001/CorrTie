from typing import TYPE_CHECKING, List

from src.rerankers.base import BaseReranker

if TYPE_CHECKING:
    from src.strategies import QueryContext


class IdentityReranker(BaseReranker):
    def _rerank(self, ctx: "QueryContext", selected_indices: List[int]) -> List[int]:
        return list(selected_indices)
