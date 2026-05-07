from typing import TYPE_CHECKING, Dict, List, Sequence

import torch
import torch.nn.functional as F

from src.config import ConfigNode, coerce_to_float, coerce_to_int
from src.logger import logger
from src.rerankers.base import BaseReranker

if TYPE_CHECKING:
    from src.strategies import QueryContext


class CorrTieReranker(BaseReranker):
    def __init__(self, cfg):
        super().__init__(cfg)
        reranker_cfg = self.cfg.get("reranker", ConfigNode())
        self.alpha = coerce_to_float(reranker_cfg.get("alpha", 0.80), 0.80, "reranker.alpha")
        self.eps = coerce_to_float(reranker_cfg.get("eps", 1.0e-8), 1.0e-8, "reranker.eps")
        self.delta = coerce_to_float(
            reranker_cfg.get("delta", 0.05),
            0.05,
            "reranker.delta",
        )
        if self.delta < 0.0:
            raise ValueError("reranker.delta must be >= 0.0")
        self.boundary_margin = coerce_to_int(
            reranker_cfg.get("boundary_margin", -1),
            -1,
            "reranker.boundary_margin",
        )
        self.memory_decay_tau = coerce_to_float(
            reranker_cfg.get("memory_decay_tau", 0.25),
            0.25,
            "reranker.memory_decay_tau",
        )
        self.pred_class_quota_slack = coerce_to_int(
            reranker_cfg.get("pred_class_quota_slack", 1),
            1,
            "reranker.pred_class_quota_slack",
        )
        self.max_memory = coerce_to_int(
            reranker_cfg.get("max_memory", 0),
            0,
            "reranker.max_memory",
        )
        self.records: List[Dict] = []
        self.class_total: Dict[int, int] = {}
        self.class_corrected: Dict[int, int] = {}

    def _base_scores(self, candidates: List[int]) -> torch.Tensor:
        n = len(candidates)
        if n <= 1:
            return torch.ones(n, dtype=torch.float32)
        return torch.linspace(1.0, 0.0, steps=n, dtype=torch.float32)

    def _auto_boundary_margin(self, budget: int) -> int:
        if self.boundary_margin >= 0:
            return int(self.boundary_margin)
        return max(1, int(self.delta * max(1, budget)))

    def _local_corr_scores(
        self,
        ctx: "QueryContext",
        features: torch.Tensor,
    ) -> torch.Tensor:
        if not self.records:
            return torch.full((features.shape[0],), 0.5, dtype=torch.float32)

        current_round = getattr(ctx, "round_idx", None)
        wrong_records = [record for record in self.records if int(record.get("corrected", 0)) == 1]
        correct_records_all = [record for record in self.records if int(record.get("corrected", 0)) == 0]
        sampled_correct_limit = min(len(correct_records_all), len(wrong_records))
        if sampled_correct_limit > 0:
            correct_records = correct_records_all[-sampled_correct_limit:]
        else:
            correct_records = []
        memory_records = wrong_records + correct_records

        if not memory_records:
            return torch.full((features.shape[0],), 0.5, dtype=torch.float32)

        memory_features = torch.stack([record["z"].float() for record in memory_records], dim=0)
        memory_corrected = torch.tensor(
            [int(record.get("corrected", 0)) for record in memory_records],
            dtype=torch.bool,
        )
        ages = []
        for record_idx, record in enumerate(memory_records):
            record_round = record.get("round")
            if current_round is not None and record_round is not None:
                age = max(0.0, float(current_round) - float(record_round))
            else:
                age = float(max(0, len(memory_records) - 1 - record_idx))
            ages.append(age)

        ages_t = torch.tensor(ages, dtype=torch.float32)
        decay = torch.exp(-self.memory_decay_tau * ages_t)
        candidate_features = F.normalize(features.float(), dim=1)
        memory_features = F.normalize(memory_features.float(), dim=1)
        similarity = candidate_features @ memory_features.T
        sim_weight = similarity.clamp_min(0.0)
        weighted_similarity = sim_weight * decay.view(1, -1)

        wrong_mass = weighted_similarity[:, memory_corrected].sum(dim=1)
        correct_mass = weighted_similarity[:, ~memory_corrected].sum(dim=1)
        total_mass = wrong_mass + correct_mass
        contrast = (wrong_mass - correct_mass) / total_mass.clamp(min=self.eps)
        contrast = torch.where(total_mass > self.eps, contrast, torch.zeros_like(contrast))
        scores = (0.5 * (contrast + 1.0)).clamp(0.0, 1.0)

        return scores

    def _count_pred_classes(
        self,
        positions: Sequence[int],
        pred_classes: torch.Tensor,
    ) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        for pos in positions:
            cls_idx = int(pred_classes[int(pos)].item())
            counts[cls_idx] = counts.get(cls_idx, 0) + 1
        return counts

    def _apply_pred_class_quota(
        self,
        boundary_order: List[int],
        fixed_positions: List[int],
        base_selected_positions: List[int],
        pred_classes: torch.Tensor,
        fill_count: int,
    ) -> List[int]:
        if fill_count <= 0:
            return []

        slack = max(0, int(self.pred_class_quota_slack))
        base_counts = self._count_pred_classes(base_selected_positions, pred_classes)
        fixed_counts = self._count_pred_classes(fixed_positions, pred_classes)
        boundary_classes = {int(pred_classes[pos].item()) for pos in boundary_order}
        quota_caps = {
            cls_idx: max(1, base_counts.get(cls_idx, 0) + slack)
            for cls_idx in boundary_classes | set(base_counts)
        }

        chosen: List[int] = []
        running_counts = dict(fixed_counts)
        for pos in boundary_order:
            cls_idx = int(pred_classes[pos].item())
            cap = quota_caps.get(cls_idx, max(1, slack))
            if running_counts.get(cls_idx, 0) < cap and len(chosen) < fill_count:
                chosen.append(pos)
                running_counts[cls_idx] = running_counts.get(cls_idx, 0) + 1

        if len(chosen) < fill_count:
            chosen_set = set(chosen)
            for pos in boundary_order:
                if pos in chosen_set:
                    continue
                chosen.append(pos)
                chosen_set.add(pos)
                if len(chosen) >= fill_count:
                    break

        return chosen[:fill_count]

    def _candidate_local_indices(self, ctx: "QueryContext", indices: List[int]) -> List[int]:
        local_by_global = {idx: local for local, idx in enumerate(ctx.unlabeled_indices)}
        missing = [idx for idx in indices if idx not in local_by_global]
        if missing:
            raise ValueError(f"CorrTie candidates are not in the current unlabeled pool: {missing[:5]}")
        return [local_by_global[idx] for idx in indices]

    def _rerank(self, ctx: "QueryContext", selected_indices: List[int]) -> List[int]:
        candidates = list(dict.fromkeys(selected_indices))
        if not candidates:
            return []

        budget = min(int(getattr(ctx, "query_budget", ctx.budget)), len(candidates))
        local_indices = self._candidate_local_indices(ctx, candidates)
        probs = ctx.unlabeled_probs[local_indices].float().detach().cpu()
        features = ctx.unlabeled_features[local_indices].float().detach().cpu()
        pred_classes = probs.argmax(dim=1)

        base_scores = self._base_scores(candidates)
        corr_scores = self._local_corr_scores(ctx, features)
        final_scores = self.alpha * base_scores + (1.0 - self.alpha) * corr_scores

        boundary_margin = self._auto_boundary_margin(budget)
        left = max(0, budget - boundary_margin)
        right = min(len(candidates), budget + boundary_margin)
        fixed_positions = list(range(left))
        base_selected_positions = list(range(budget))
        fill_count = max(0, budget - len(fixed_positions))

        boundary_order = sorted(
            range(left, right),
            key=lambda i: (-final_scores[i].item(), i),
        )
        chosen_boundary = self._apply_pred_class_quota(
            boundary_order=boundary_order,
            fixed_positions=fixed_positions,
            base_selected_positions=base_selected_positions,
            pred_classes=pred_classes,
            fill_count=fill_count,
        )
        selected = [candidates[pos] for pos in fixed_positions + chosen_boundary[:fill_count]]

        logger.info(
            "CorrTie | "
            f"memory={len(self.records)} "
            f"shortlist={len(candidates)} "
            f"budget={budget} "
            f"boundary=[{left}:{right}] "
            f"expand_ratio={self.expand_ratio:.2f} "
            f"alpha={self.alpha:.2f} "
            f"delta={self.delta:.3f}"
        )
        return selected

    def update_memory(self, ctx: "QueryContext", selected_indices: List[int]) -> None:
        if not selected_indices:
            return

        indices = list(selected_indices)
        local_indices = self._candidate_local_indices(ctx, indices)
        logits = ctx.unlabeled_logits[local_indices].float()
        probs = F.softmax(logits, dim=-1).cpu()
        features = ctx.unlabeled_features[local_indices].float().cpu()
        pred_classes = probs.argmax(dim=1)
        true_labels = ctx.trainer.extract_labels(ctx.train_dataset, indices).cpu()
        corrected = pred_classes != true_labels

        added_corrected = int(corrected.sum().item())
        for row_idx, dataset_idx in enumerate(indices):
            pred_cls = int(pred_classes[row_idx].item())
            is_corrected = int(corrected[row_idx].item())
            self.records.append({
                "index": int(dataset_idx),
                "z": features[row_idx],
                "p": probs[row_idx],
                "predicted_class": pred_cls,
                "true_label": int(true_labels[row_idx].item()),
                "corrected": is_corrected,
                "round": getattr(ctx, "round_idx", None),
            })
            self.class_total[pred_cls] = self.class_total.get(pred_cls, 0) + 1
            self.class_corrected[pred_cls] = self.class_corrected.get(pred_cls, 0) + is_corrected

        if self.max_memory > 0 and len(self.records) > self.max_memory:
            self._trim_memory()

        logger.info(
            "CorrTie memory | "
            f"added={len(indices)} "
            f"corrected={added_corrected} "
            f"total={len(self.records)}"
        )

    def _trim_memory(self) -> None:
        overflow = len(self.records) - self.max_memory
        if overflow <= 0:
            return
        removed = self.records[:overflow]
        self.records = self.records[overflow:]
        for record in removed:
            pred_cls = int(record["predicted_class"])
            self.class_total[pred_cls] = max(0, self.class_total.get(pred_cls, 0) - 1)
            self.class_corrected[pred_cls] = max(
                0,
                self.class_corrected.get(pred_cls, 0) - int(record["corrected"]),
            )

    def state_dict(self) -> dict:
        return {
            "records": self.records,
            "class_total": self.class_total,
            "class_corrected": self.class_corrected,
        }

    def load_state_dict(self, state: dict) -> None:
        if not state:
            return
        self.records = list(state.get("records", []))
        self.class_total = {int(k): int(v) for k, v in state.get("class_total", {}).items()}
        self.class_corrected = {
            int(k): int(v)
            for k, v in state.get("class_corrected", {}).items()
        }
