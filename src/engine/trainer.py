import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from typing import List

from src.config import ConfigNode, coerce_to_str, coerce_to_int, coerce_to_float
from src.logger import logger
from src.utils import resolve_torch_device, compute_metrics, format_params


class BaseTrainer:
    DEFAULT_LR = 0.002

    def __init__(self, cfg, classnames: List[str], device: str = "cuda"):
        if not isinstance(cfg, ConfigNode):
            cfg = ConfigNode(cfg)
        self.cfg = cfg
        self.training_cfg = cfg.get("training", ConfigNode())
        self.model_cfg = cfg.get("model", ConfigNode())
        self.classnames = classnames
        self.device = resolve_torch_device(
            self.training_cfg.get("device", device), default="cuda:0", key="training.device"
        )

        self.model: nn.Module = None
        self.optimizer = None
        self.scheduler = None
        self.initial_model_state = None

        self._build_model()
        self._setup_optimizer()

        precision_mode = coerce_to_str(self.training_cfg.get("precision", "fp32"), "fp32")
        from torch.cuda.amp import GradScaler
        self.scaler = GradScaler() if precision_mode == "amp" else None

    def _build_model(self):
        raise NotImplementedError("Subclass must implement _build_model()")

    def _setup_optimizer(self):
        lr = coerce_to_float(self.training_cfg.get("learning_rate", self.DEFAULT_LR), self.DEFAULT_LR)
        weight_decay = coerce_to_float(self.training_cfg.get("weight_decay", 0.0005), 0.0005)
        momentum = coerce_to_float(self.training_cfg.get("momentum", 0.9), 0.9)
        optimizer_type = coerce_to_str(self.training_cfg.get("optimizer", "SGD"), "SGD")
        trainable_params = self._get_trainable_params()

        if optimizer_type == "AdamW":
            self.optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)
        elif optimizer_type == "Adam":
            self.optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)
        else:
            self.optimizer = torch.optim.SGD(
                trainable_params, lr=lr, weight_decay=weight_decay, momentum=momentum
            )

        num_epochs = coerce_to_int(self.training_cfg.get("epochs", 200), 200)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=num_epochs)

    def _get_trainable_params(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def reset_model(self):
        self.model.load_state_dict(self.initial_model_state)
        self.model.to(self.device)

    def reset_optimizer_scheduler(self):
        self._setup_optimizer()

    def train_step(self, batch):
        images, labels = batch
        images = images.to(self.device)
        labels = labels.to(self.device)
        self.model.train()

        precision = coerce_to_str(self.training_cfg.get("precision", "fp32"), "fp32")
        if precision == "amp":
            from torch.cuda.amp import autocast
            with autocast():
                logits = self.model(images)
                loss = F.cross_entropy(logits, labels)
            self.optimizer.zero_grad()
            if self.scaler is not None:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
        else:
            logits = self.model(images)
            loss = F.cross_entropy(logits, labels)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

        _, predicted = torch.max(logits.data, 1)
        correct = (predicted == labels).sum().item()
        accuracy = 100 * correct / labels.size(0)
        return {"loss": loss.item(), "accuracy": accuracy}

    def evaluate(self, dataloader):
        self.model.eval()
        correct = 0
        total = 0
        running_loss = 0.0
        steps = 0
        all_preds = []
        all_labels_list = []

        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(self.device)
                labels = labels.to(self.device)
                logits = self.model(images)
                loss = F.cross_entropy(logits, labels)
                running_loss += loss.item()
                steps += 1
                _, predicted = torch.max(logits.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                all_preds.extend(predicted.cpu().numpy())
                all_labels_list.extend(labels.cpu().numpy())

        metrics = compute_metrics(all_labels_list, all_preds)
        metrics["loss"] = running_loss / max(1, steps)
        metrics["predictions"] = all_preds
        metrics["true_labels"] = all_labels_list
        return metrics

    def save_model(self, path: str):
        checkpoint = {
            "prompt_learner_state_dict": self.model.prompt_learner.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "cfg": self.cfg,
        }
        torch.save(checkpoint, path)

    def load_model(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        state_dict = checkpoint.get("prompt_learner_state_dict", {})
        state_dict.pop("token_prefix", None)
        state_dict.pop("token_suffix", None)
        self.model.prompt_learner.load_state_dict(state_dict, strict=False)
        if self.optimizer and checkpoint.get("optimizer_state_dict"):
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if self.scheduler and checkpoint.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        logger.info(f"Model loaded from {path}")

    def get_checkpoint_state(self):
        return {
            "kind": "prompt_ctx",
            "ctx": self.model.prompt_learner.ctx.detach().cpu(),
        }

    def load_checkpoint_state(self, state: dict) -> bool:
        if "ctx" in state and hasattr(self.model, "prompt_learner"):
            self.model.prompt_learner.ctx.data = state["ctx"].to(
                device=self.model.prompt_learner.ctx.device,
                dtype=self.model.prompt_learner.ctx.dtype,
            )
            return True
        return False

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        with torch.no_grad():
            return self.model.encode_image(images.to(self.device))

    def forward_from_features(self, features: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Subclass must implement forward_from_features")

    def forward_from_features_with_grad(
        self,
        features: torch.Tensor,
        detach_features: bool = True,
    ) -> torch.Tensor:
        raise NotImplementedError("Subclass must implement forward_from_features_with_grad")

    def get_text_features_with_grad(self):
        raise NotImplementedError

    def extract_features(self, dataset, indices: List[int]) -> torch.Tensor:
        if not indices:
            return torch.zeros(0, dtype=torch.float32)
        subset = Subset(dataset, indices)
        num_workers = self.cfg.get("data", ConfigNode()).get("num_workers", 4)
        loader = DataLoader(subset, batch_size=256, shuffle=False, num_workers=num_workers)
        features = []
        self.model.eval()
        with torch.no_grad():
            for images, _ in loader:
                images = images.to(self.device)
                feats = self.model.encode_image(images)
                features.append(feats.cpu())
        return torch.cat(features, dim=0)

    def extract_logits(self, dataset, indices: List[int]) -> torch.Tensor:
        if not indices:
            return torch.zeros(0, dtype=torch.float32)
        subset = Subset(dataset, indices)
        num_workers = self.cfg.get("data", ConfigNode()).get("num_workers", 4)
        loader = DataLoader(subset, batch_size=256, shuffle=False, num_workers=num_workers)
        all_logits = []
        self.model.eval()
        with torch.no_grad():
            for images, _ in loader:
                images = images.to(self.device)
                logits = self.model(images)
                all_logits.append(logits.cpu())
        return torch.cat(all_logits, dim=0)

    def extract_labels(self, dataset, indices: List[int]) -> torch.Tensor:
        labels = [dataset[i][1] for i in indices]
        return torch.tensor(labels, dtype=torch.long)

    def extract_gradient_embeddings(self, dataset, indices: List[int]) -> torch.Tensor:
        if not indices:
            return torch.zeros(0, dtype=torch.float32)
        subset = Subset(dataset, indices)
        num_workers = self.cfg.get("data", ConfigNode()).get("num_workers", 4)
        loader = DataLoader(subset, batch_size=64, shuffle=False, num_workers=num_workers)
        embeddings = []
        self.model.eval()
        for images, _ in loader:
            images = images.to(self.device)
            feats = self.model.encode_image(images)
            logits = self.forward_from_features_with_grad(feats)
            probs = F.softmax(logits, dim=-1)
            pred_labels = probs.argmax(dim=-1)
            loss = F.cross_entropy(logits, pred_labels)
            self.optimizer.zero_grad()
            loss.backward()
            with torch.no_grad():
                grad_emb = torch.einsum("bi,bj->bij", feats.detach(), (probs - F.one_hot(pred_labels, probs.size(1)).float()).detach())
                embeddings.append(grad_emb.view(grad_emb.size(0), -1).cpu())
        return torch.cat(embeddings, dim=0)

    def get_prompt_parameters(self) -> List[nn.Parameter]:
        return [p for p in self.model.prompt_learner.parameters() if p.requires_grad]

    def compute_logits_with_grad(self, dataset, indices: List[int], batch_size: int = 128):
        if not indices:
            return torch.zeros(0, dtype=torch.float32)
        subset = Subset(dataset, indices)
        num_workers = coerce_to_int(self.cfg.get("data", ConfigNode()).get("num_workers", 4), 4)
        use_persistent = num_workers > 0
        loader = DataLoader(
            subset, batch_size=batch_size, shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=use_persistent if num_workers > 0 else False,
            prefetch_factor=2 if num_workers > 0 else None,
        )
        all_logits = []
        self.model.eval()
        for images, _ in loader:
            images = images.to(self.device, non_blocking=True)
            with torch.no_grad():
                images = images.detach()
            logits = self.model(images)
            all_logits.append(logits)
        return torch.cat(all_logits, dim=0)
