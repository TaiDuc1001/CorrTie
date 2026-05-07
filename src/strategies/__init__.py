from src.strategies.base import BaseStrategy, QueryContext
from src.strategies.random import RandomStrategy
from src.strategies.entropy import EntropyStrategy
from src.strategies.cec import CECStrategy
from src.strategies.badge import BadgeStrategy
from src.strategies.gcnal import GCNALStrategy

STRATEGY_REGISTRY = {
    "random": RandomStrategy,
    "entropy": EntropyStrategy,
    "cec": CECStrategy,
    "badge": BadgeStrategy,
    "gcnal": GCNALStrategy,
}


def build_strategy(name: str, cfg) -> BaseStrategy:
    name = name.lower()
    if name not in STRATEGY_REGISTRY:
        raise ValueError(f"Unknown strategy '{name}'. Available: {list(STRATEGY_REGISTRY)}")
    return STRATEGY_REGISTRY[name](cfg)
