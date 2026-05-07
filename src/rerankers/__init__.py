from src.rerankers.base import BaseReranker
from src.rerankers.corrtie import CorrTieReranker
from src.rerankers.identity import IdentityReranker


RERANKER_REGISTRY = {
    "corrtie": CorrTieReranker,
    "identity": IdentityReranker,
}


def build_reranker(name: str, cfg) -> BaseReranker:
    name = name.lower()
    if name not in RERANKER_REGISTRY:
        raise ValueError(f"Unknown reranker '{name}'. Available: {list(RERANKER_REGISTRY)}")
    return RERANKER_REGISTRY[name](cfg)
