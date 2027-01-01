import math
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from algorithm.Base import BaseClient, BaseServer




class StepLogger:
    def __init__(self, prefix: str, enabled: bool = True):
        self.prefix = prefix
        self.enabled = bool(enabled)

    def log(self, message: str):
        if self.enabled:
            print(f"[{self.prefix}] {message}")

    @contextmanager
    def step(self, message: str):
        if self.enabled:
            print(f"[{self.prefix}] {message} ...")
        start = time.perf_counter()
        try:
            yield
        finally:
            if self.enabled:
                elapsed = time.perf_counter() - start
                print(f"[{self.prefix}] {message} done in {elapsed:.2f}s")


def _arg(args, name: str, default):
    return getattr(args, name, default)


def _payload_mb(obj) -> float:
    """Approximate raw tensor/array payload size in MiB."""
    if obj is None:
        return 0.0
    if torch.is_tensor(obj):
        return (obj.numel() * obj.element_size()) / (1024.0**2)
    if isinstance(obj, np.ndarray):
        return obj.nbytes / (1024.0**2)
    if isinstance(obj, dict):
        return sum(_payload_mb(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_payload_mb(v) for v in obj)
    if isinstance(obj, (float, np.floating, int, np.integer, bool)):
        return 8.0 / (1024.0**2)
    return 0.0


def _infer_num_classes(data, args=None) -> int:
    if args is not None and hasattr(args, "num_classes"):
        return int(args.num_classes)
    return int(data.y.max().item()) + 1


def _extract_model_outputs(model, data):
    
    output = model(data)
    if isinstance(output, (tuple, list)):
        if len(output) >= 2:
            return output[0], output[1]
        return output[0], output[0]
    return output, output


def _normalize_nonnegative(values: Sequence[float]) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    if x.size == 0:
        return x
    x = np.clip(x, 0.0, None)
    total = float(x.sum())
    if total <= 1e-12:
        return np.ones_like(x) / float(x.size)
    return x / total


def _normalize_with_floor(values: np.ndarray, floor: float) -> np.ndarray:
    x = np.asarray(values, dtype=np.float64)
    x = np.clip(x, 0.0, None)
    if x.sum() <= 1e-12:
        x = np.ones_like(x) / float(len(x))
    else:
        x = x / x.sum()

    if floor > 0.0:
        x = np.maximum(x, float(floor))
        x = x / x.sum()
    return x




@dataclass(frozen=True)
class CDRAConfig:
    # Canonical ablation switch. Accepted values are listed in
    # ABLATION_CHOICES below.
    ablation: str = "full"

    # Multi-scale class diffusion
    diffusion_hops: int = 3
    min_upload_support: int = 1

    # Leave-one-client-out reliability reference
    leave_one_out: bool = True

    # Reliability score
    diffusion_temp: float = 1.5
    diffusion_margin_coef: float = 1.0
    margin_normalization: str = "median_abs"  # none | median_abs | q90_abs | std
    min_margin_scale: float = 0.05
    logit_clip: float = 20.0

    # Class-support / client-size reliability priors
    support_gamma: float = 0.5
    min_support_floor: float = 0.05
    use_size_prior: bool = True
    use_support_prior: bool = True

    # Convert local class reliabilities into final class-wise ensemble weights
    global_temp: float = 1.5
    weight_floor: float = 0.02
    classwise_blend: float = 0.80

    # Diagnostics
    verbose: bool = True

    @classmethod
    def from_args(cls, args) -> "CDRAConfig":
        requested_ablation = str(
            _arg(args, "cdra_ablation", "full")
        ).strip().lower().replace("-", "_")
        requested_ablation = {
            "flobal_cdra": "global_cdra",
            "global": "global_cdra",
            "no_loo": "cdra_without_loo",
        }.get(requested_ablation, requested_ablation)

        ablation_choices = {
            "uniform",
            "size_only",
            "support_only",
            "diffusion_only",
            "global_cdra",
            "cdra_without_loo",
            "full",
        }
        if requested_ablation not in ablation_choices:
            raise ValueError(
                "cdra_ablation must be one of: "
                + ", ".join(sorted(ablation_choices))
            )

        cfg = cls(
            ablation=requested_ablation,
            diffusion_hops=max(1, int(_arg(args, "cdra_diffusion_hops", 3))),
            min_upload_support=max(
                1, int(_arg(args, "cdra_min_upload_support", 1))
            ),
            leave_one_out=bool(_arg(args, "cdra_leave_one_out", True)),
            diffusion_temp=max(
                1e-8, float(_arg(args, "cdra_diffusion_temp", 1.5))
            ),
            diffusion_margin_coef=float(
                _arg(args, "cdra_diffusion_margin_coef", 1.0)
            ),
            margin_normalization=str(
                _arg(args, "cdra_margin_normalization", "median_abs")
            ).strip().lower(),
            min_margin_scale=max(
                1e-12, float(_arg(args, "cdra_min_margin_scale", 0.05))
            ),
            logit_clip=max(0.0, float(_arg(args, "cdra_logit_clip", 20.0))),
            support_gamma=float(_arg(args, "cdra_support_gamma", 0.5)),
            min_support_floor=max(
                0.0, float(_arg(args, "cdra_min_support_floor", 0.05))
            ),
            use_size_prior=bool(_arg(args, "cdra_use_size_prior", True)),
            use_support_prior=bool(_arg(args, "cdra_use_support_prior", True)),
            global_temp=max(1e-8, float(_arg(args, "cdra_global_temp", 1.5))),
            weight_floor=max(0.0, float(_arg(args, "cdra_weight_floor", 0.02))),
            classwise_blend=float(_arg(args, "cdra_classwise_blend", 0.80)),
            verbose=bool(_arg(args, "cdra_verbose", True)),
        )

        if cfg.margin_normalization not in {
            "none",
            "median_abs",
            "q90_abs",
            "std",
        }:
            raise ValueError(
                "cdra_margin_normalization must be one of: "
                "none, median_abs, q90_abs, std"
            )

        if not (0.0 <= cfg.classwise_blend <= 1.0):
            raise ValueError("cdra_classwise_blend must be in [0, 1]")

        return cfg

    @property
    def effective_leave_one_out(self) -> bool:
        if self.ablation == "cdra_without_loo":
            return False
        if self.ablation == "full":
            return True
        return bool(self.leave_one_out)

    @property
    def effective_use_size_prior(self) -> bool:
        if self.ablation == "diffusion_only":
            return False
        return bool(self.use_size_prior)

    @property
    def effective_use_support_prior(self) -> bool:
        if self.ablation == "diffusion_only":
            return False
        return bool(self.use_support_prior)




def _symmetric_normalized_adjacency(
    edge_index: torch.Tensor,
    num_nodes: int,
    device: torch.device,
) -> torch.Tensor:

    edge_index = edge_index.to(device)
    row, col = edge_index[0], edge_index[1]

    loops = torch.arange(num_nodes, dtype=torch.long, device=device)
    row = torch.cat([row, loops], dim=0)
    col = torch.cat([col, loops], dim=0)

    degree = torch.zeros(num_nodes, dtype=torch.float32, device=device)
    degree.index_add_(
        0,
        row,
        torch.ones_like(row, dtype=torch.float32, device=device),
    )
    inv_sqrt_degree = degree.clamp_min(1.0).pow(-0.5)
    values = inv_sqrt_degree[row] * inv_sqrt_degree[col]

    indices = torch.stack([row, col], dim=0)
    return torch.sparse_coo_tensor(
        indices,
        values,
        (num_nodes, num_nodes),
        device=device,
    ).coalesce()


@torch.no_grad()
def build_class_diffusion_signatures(
    data,
    num_classes: int,
    diffusion_hops: int,
    min_upload_support: int,
    device: torch.device,
):
    
    H = int(diffusion_hops)
    C = int(num_classes)
    N = int(data.y.numel())

    y = data.y.to(device)
    train_mask = data.train_mask.to(device).bool()

    # Training-label indicator matrix Y in R^{N x C}.
    Y = torch.zeros((N, C), dtype=torch.float32, device=device)
    train_idx = torch.where(train_mask)[0]
    if train_idx.numel() > 0:
        Y[train_idx, y[train_idx]] = 1.0

    # Exact local training support of each class.
    counts = torch.zeros(C, dtype=torch.float32, device=device)
    if train_idx.numel() > 0:
        counts.index_add_(
            0,
            y[train_idx],
            torch.ones(train_idx.numel(), dtype=torch.float32, device=device),
        )

    # Shared graph diffusion operator inside this client graph.
    P = _symmetric_normalized_adjacency(data.edge_index, N, device)

    # Multi-scale class mixing matrices:
    #   M^(h) = RowNorm(Y^T P^h Y)
    Z = Y
    diffusion_matrices: List[torch.Tensor] = []
    for _hop in range(1, H + 1):
        Z = torch.sparse.mm(P, Z)
        M = Y.T @ Z

        # Numerical guard; P and Y are nonnegative, so negatives can only be
        # tiny floating-point artifacts.
        M = M.clamp_min(0.0)

        # Every class row is treated as a probability-like distribution over
        # destination classes at this diffusion scale.
        row_sum = M.sum(dim=1, keepdim=True)
        M = M / row_sum.clamp_min(1e-12)
        diffusion_matrices.append(M)

    exact_counts = counts.detach().cpu().numpy().astype(np.float64)

    signatures: Dict[int, np.ndarray] = {}
    diagnostics: Dict[int, Dict[str, float]] = {}

    for c in range(C):
        n_c = int(exact_counts[c])
        if n_c < int(min_upload_support):
            continue

        signature = torch.stack(
            [M[c] for M in diffusion_matrices],
            dim=0,
        )  # [H, C]

        signature_np = signature.detach().cpu().numpy().astype(np.float32)
        signatures[c] = signature_np

        # mixing profile is across hops.
        p = np.clip(signature_np.astype(np.float64), 1e-12, 1.0)
        entropy_per_hop = -(p * np.log(p)).sum(axis=1)
        diagnostics[c] = {
            "count": float(n_c),
            "signature_norm": float(np.linalg.norm(signature_np)),
            "mean_hop_entropy": float(np.mean(entropy_per_hop)),
        }

    # Small classes are deliberately not represented in the transmitted count
    # vector either. This is suppression, not formal DP.
    uploaded_counts = exact_counts.copy()
    uploaded_counts[uploaded_counts < int(min_upload_support)] = 0.0

    return signatures, uploaded_counts, diagnostics





def hellinger_distance(signature_a: np.ndarray, signature_b: np.ndarray) -> float:
    p = np.asarray(signature_a, dtype=np.float64)
    q = np.asarray(signature_b, dtype=np.float64)

    p = np.clip(p, 0.0, None)
    q = np.clip(q, 0.0, None)

    p = p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)
    q = q / np.clip(q.sum(axis=1, keepdims=True), 1e-12, None)

    h2_per_hop = 0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2, axis=1)
    return float(np.sqrt(max(0.0, float(np.mean(h2_per_hop)))))


def _diffusion_center(signatures, masses) -> np.ndarray:
    if len(signatures) == 0:
        raise ValueError("Cannot construct a diffusion center from no signatures")

    if len(signatures) == 1:
        center = np.asarray(signatures[0], dtype=np.float64).copy()
    else:
        weights = _normalize_nonnegative(masses)
        center = sum(
            float(w) * np.asarray(s, dtype=np.float64)
            for w, s in zip(weights, signatures)
        )

    center = np.clip(center, 0.0, None)
    center = center / np.clip(center.sum(axis=1, keepdims=True), 1e-12, None)
    return center


@dataclass
class DiffusionAtom:
    client_id: int
    cls: int
    mass: float
    signature: np.ndarray


def _group_atoms_by_class(atoms: Sequence[DiffusionAtom], num_classes: int):
    grouped: List[List[DiffusionAtom]] = [[] for _ in range(num_classes)]
    for atom in atoms:
        grouped[int(atom.cls)].append(atom)
    return grouped


def _compute_global_class_diffusion_centers(
    atoms: Sequence[DiffusionAtom],
    num_classes: int,
):
    grouped = _group_atoms_by_class(atoms, num_classes)
    centers: Dict[int, np.ndarray] = {}
    signature_map: Dict[tuple, np.ndarray] = {}

    for c, bucket in enumerate(grouped):
        if not bucket:
            continue

        centers[c] = _diffusion_center(
            [atom.signature for atom in bucket],
            [atom.mass for atom in bucket],
        )

        for atom in bucket:
            signature_map[(int(atom.client_id), int(c))] = np.asarray(
                atom.signature,
                dtype=np.float64,
            )

    return centers, signature_map


def _compute_leave_one_out_diffusion_centers(
    atoms: Sequence[DiffusionAtom],
    num_classes: int,
):
    grouped = _group_atoms_by_class(atoms, num_classes)
    loo_centers: Dict[tuple, Optional[np.ndarray]] = {}

    for c, bucket in enumerate(grouped):
        client_ids = sorted({int(atom.client_id) for atom in bucket})

        for cid in client_ids:
            remaining = [
                atom for atom in bucket if int(atom.client_id) != int(cid)
            ]
            key = (int(cid), int(c))

            if not remaining:
                loo_centers[key] = None
            else:
                loo_centers[key] = _diffusion_center(
                    [atom.signature for atom in remaining],
                    [atom.mass for atom in remaining],
                )

    return loo_centers





def _robust_margin_scale(
    margins: np.ndarray,
    observed: np.ndarray,
    method: str,
    min_scale: float,
) -> float:
    
    valid = np.isfinite(margins) & np.asarray(observed, dtype=bool)
    finite = margins[valid]
    if finite.size == 0 or method == "none":
        return 1.0

    absolute = np.abs(finite)

    if method == "median_abs":
        scale = float(np.median(absolute))
    elif method == "q90_abs":
        scale = float(np.quantile(absolute, 0.90))
    elif method == "std":
        scale = float(np.std(finite))
    else:
        raise ValueError(f"Unknown CDRA margin normalization: {method}")

    return max(scale, float(min_scale))


def compute_class_diffusion_reliability_weights(
    client_ids,
    client_class_counts,
    signature_map,
    class_centers,
    loo_centers,
    client_size_weights,
    num_classes: int,
    cfg: CDRAConfig,
    logger: StepLogger,
):

    K = len(client_ids)
    C = int(num_classes)


    if cfg.ablation == "uniform":
        global_weights = np.ones(K, dtype=np.float64) / max(K, 1)
        classwise_weights = np.repeat(global_weights[:, None], C, axis=1)
        return global_weights, classwise_weights, {
            "ablation": cfg.ablation,
            "margin_scale": 1.0,
            "margin_matrix": np.full((K, C), np.nan),
        }

    if cfg.ablation == "size_only":
        global_weights = _normalize_nonnegative(client_size_weights)
        classwise_weights = np.repeat(global_weights[:, None], C, axis=1)
        return global_weights, classwise_weights, {
            "ablation": cfg.ablation,
            "margin_scale": 1.0,
            "margin_matrix": np.full((K, C), np.nan),
        }

    if cfg.ablation == "support_only":
        count_matrix = np.stack(
            [np.asarray(x, dtype=np.float64) for x in client_class_counts],
            axis=0,
        )
        classwise_weights = np.zeros((K, C), dtype=np.float64)
        for c in range(C):
            support_scores = np.clip(count_matrix[:, c], 0.0, None)
            support_scores = support_scores ** cfg.support_gamma
            classwise_weights[:, c] = _normalize_nonnegative(support_scores)
        global_scores = np.sum(count_matrix, axis=1) ** cfg.support_gamma
        global_weights = _normalize_nonnegative(global_scores)
        return global_weights, classwise_weights, {
            "ablation": cfg.ablation,
            "margin_scale": 1.0,
            "margin_matrix": np.full((K, C), np.nan),
        }

    margins = np.full((K, C), np.nan, dtype=np.float64)
    margin_observed = np.zeros((K, C), dtype=bool)
    positive_distances = np.full((K, C), np.nan, dtype=np.float64)
    negative_distances = np.full((K, C), np.nan, dtype=np.float64)

    for k, cid in enumerate(client_ids):
        counts = np.asarray(client_class_counts[k], dtype=np.float64)

        for c in range(C):
            key = (int(cid), int(c))
            if counts[c] <= 0.0:
                continue
            if key not in signature_map:
                continue
            if c not in class_centers:
                continue

            signature = signature_map[key]

            if cfg.effective_leave_one_out:
                positive_reference = loo_centers.get(key, None)
            else:
                positive_reference = class_centers[c]

            if positive_reference is None:
                margins[k, c] = 0.0
                positive_distances[k, c] = np.nan
                negative_distances[k, c] = np.nan
                continue

            d_pos = hellinger_distance(signature, positive_reference)

            negative_candidates = []
            for other_class, global_other_center in class_centers.items():
                if int(other_class) == int(c):
                    continue

                if cfg.effective_leave_one_out:
                    other_key = (int(cid), int(other_class))
                    other_reference = loo_centers.get(
                        other_key,
                        global_other_center,
                    )
                    if other_reference is None:
                        other_reference = global_other_center
                else:
                    other_reference = global_other_center

                negative_candidates.append(
                    hellinger_distance(signature, other_reference)
                )

            if not negative_candidates:
                margins[k, c] = 0.0
                positive_distances[k, c] = d_pos
                negative_distances[k, c] = np.nan
                continue

            d_neg = float(min(negative_candidates))
            positive_distances[k, c] = d_pos
            negative_distances[k, c] = d_neg
            margins[k, c] = d_neg - d_pos
            margin_observed[k, c] = True

    margin_scale = _robust_margin_scale(
        margins,
        margin_observed,
        cfg.margin_normalization,
        cfg.min_margin_scale,
    )
    logger.log(
        f"diffusion margin normalization={cfg.margin_normalization} "
        f"scale={margin_scale:.6f}"
    )

    class_raw = np.zeros((K, C), dtype=np.float64)
    global_raw = np.zeros(K, dtype=np.float64)

    for k, (cid, size_weight) in enumerate(
        zip(client_ids, client_size_weights)
    ):
        counts = np.asarray(client_class_counts[k], dtype=np.float64)

        global_numerator = 0.0
        global_denominator = 0.0

        for c in range(C):
            if not np.isfinite(margins[k, c]):
                continue

            support = max(float(counts[c]), cfg.min_support_floor)
            normalized_margin = float(margins[k, c]) / margin_scale

            logit = (
                cfg.diffusion_margin_coef
                * normalized_margin
                / cfg.diffusion_temp
            )
            logit = float(np.clip(logit, -cfg.logit_clip, cfg.logit_clip))

            size_factor = (
                float(size_weight) ** 0.5
                if cfg.effective_use_size_prior
                else 1.0
            )
            support_factor = (
                support ** cfg.support_gamma
                if cfg.effective_use_support_prior
                else 1.0
            )
            diffusion_factor = math.exp(logit)

            score = size_factor * support_factor * diffusion_factor
            class_raw[k, c] = score

            aggregation_weight = (
                support if cfg.effective_use_support_prior else 1.0
            )
            global_numerator += aggregation_weight * score
            global_denominator += aggregation_weight

        global_raw[k] = global_numerator / max(global_denominator, 1e-12)
        logger.log(
            f"client={cid} global diffusion reliability={global_raw[k]:.6f}"
        )

    global_logits = np.log(global_raw + 1e-12) / cfg.global_temp
    global_logits -= np.max(global_logits)
    global_weights = _normalize_with_floor(
        np.exp(global_logits),
        cfg.weight_floor,
    )

    # Final class-wise reliability weights.
    classwise_weights = np.zeros_like(class_raw)
    for c in range(C):
        if class_raw[:, c].sum() <= 1e-12:
            class_vector = global_weights.copy()
        else:
            class_vector = _normalize_with_floor(
                class_raw[:, c],
                cfg.weight_floor,
            )

        blend = 1.0 if cfg.ablation == "diffusion_only" else cfg.classwise_blend
        class_vector = blend * class_vector + (1.0 - blend) * global_weights
        class_vector /= max(class_vector.sum(), 1e-12)
        classwise_weights[:, c] = class_vector

        logger.log(
            f"class={c} diffusion reliability weights="
            f"{np.round(class_vector, 4).tolist()}"
        )

    logger.log(
        f"global stabilizing weights={np.round(global_weights, 4).tolist()}"
    )

    finite_margins = margins[
        np.isfinite(margins) & margin_observed
    ]
    if finite_margins.size:
        q10, q50, q90 = np.quantile(finite_margins, [0.10, 0.50, 0.90])
        logger.log(
            "diffusion margins raw: "
            f"q10={q10:.4f}, median={q50:.4f}, q90={q90:.4f}"
        )
        logger.log(
            "diffusion |margin| mean="
            f"{np.mean(np.abs(finite_margins)):.6f}"
        )

    if cfg.ablation == "global_cdra":
        # One client reliability vector shared by every output class.
        classwise_weights = np.repeat(global_weights[:, None], C, axis=1)

    diagnostics = {
        "ablation": cfg.ablation,
        "margin_scale": float(margin_scale),
        "margin_matrix": margins,
        "margin_observed_matrix": margin_observed,
        "observed_margin_fraction": float(np.mean(margin_observed)),
        "positive_distance_matrix": positive_distances,
        "negative_distance_matrix": negative_distances,
        "mean_margin": (
            float(np.mean(finite_margins)) if finite_margins.size else 0.0
        ),
        "mean_absolute_margin": (
            float(np.mean(np.abs(finite_margins)))
            if finite_margins.size
            else 0.0
        ),
    }

    return global_weights, classwise_weights, diagnostics




class CDRAClient(BaseClient):
    def __init__(self, args, model, data, client_id: Optional[int] = None):
        super().__init__(args, model, data)

        self.args = args
        self.config = CDRAConfig.from_args(args)
        self.client_id = client_id
        self.device = torch.device(
            f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu"
        )
        self.num_classes = _infer_num_classes(data, args)

        self.best_state = None
        self.diffusion_payload = None
        self.diffusion_diagnostics = {}

        client_name = (
            self.client_id if self.client_id is not None else "NA"
        )
        self._logger = StepLogger(
            f"CDRA-CLIENT-{client_name}",
            self.config.verbose,
        )

    def train(self):
        """One-shot local GNN training."""
        if self.best_state is not None:
            return 0.0

        best_val = -1.0
        best_state_dict = None
        last_loss = 0.0

        local_epochs = int(_arg(self.args, "sf_local_epochs", 100))
        eval_every = max(1, int(_arg(self.args, "sf_eval_every", 5)))
        use_best_ckpt = bool(_arg(self.args, "sf_use_best_ckpt", True))

        with self._logger.step("one-shot local training"):
            for epoch in range(local_epochs):
                self.model.train()
                self.optimizer.zero_grad(set_to_none=True)

                _, output = _extract_model_outputs(self.model, self.data)
                loss = F.nll_loss(
                    output[self.data.train_mask],
                    self.data.y[self.data.train_mask],
                )
                loss.backward()
                self.optimizer.step()
                last_loss = float(loss.item())

                should_evaluate = (
                    use_best_ckpt
                    and (epoch + 1) % eval_every == 0
                    and int(self.data.val_mask.sum().item()) > 0
                )
                if should_evaluate:
                    self.model.eval()
                    with torch.no_grad():
                        _, validation_output = _extract_model_outputs(
                            self.model,
                            self.data,
                        )

                    validation_prediction = validation_output[
                        self.data.val_mask
                    ].argmax(dim=1)
                    validation_target = self.data.y[self.data.val_mask]
                    validation_accuracy = float(
                        (
                            validation_prediction == validation_target
                        ).float().mean().item()
                    )

                    if validation_accuracy > best_val:
                        best_val = validation_accuracy
                        best_state_dict = {
                            name: value.detach().cpu().clone()
                            for name, value in self.model.state_dict().items()
                        }

        if use_best_ckpt and best_state_dict is not None:
            self.model.load_state_dict(
                {
                    name: value.to(self.device)
                    for name, value in best_state_dict.items()
                }
            )

        self.best_state = {
            name: value.detach().cpu().clone()
            for name, value in self.model.state_dict().items()
        }

        self._logger.log(
            f"stored local model ≈ {_payload_mb(self.best_state):.2f} MB | "
            f"best_val={best_val:.4f} | final_loss={last_loss:.6f}"
        )
        return last_loss

    @torch.no_grad()
    def prepare_class_diffusion_payload(self):
        if self.best_state is None:
            self.train()

        with self._logger.step("constructing multi-scale class diffusion signatures"):
            signatures, class_counts, diagnostics = build_class_diffusion_signatures(
                data=self.data,
                num_classes=self.num_classes,
                diffusion_hops=self.config.diffusion_hops,
                min_upload_support=self.config.min_upload_support,
                device=self.device,
            )

        self.diffusion_diagnostics = diagnostics
        self.diffusion_payload = {
            "class_diffusion_signatures": signatures,
            "class_support_counts": class_counts,
            "diffusion_hops": int(self.config.diffusion_hops),
            "num_classes": int(self.num_classes),
        }

        self._logger.log(
            f"class-diffusion payload ≈ "
            f"{_payload_mb(self.diffusion_payload):.4f} MB | "
            f"hops={self.config.diffusion_hops} | "
            f"uploaded_classes={len(signatures)}/{self.num_classes}"
        )

        return self.diffusion_payload





class CDRAServer(BaseServer):
    def __init__(self, args, clients, model, data, logger):
        super().__init__(args, clients, model, data, logger)

        self.args = args
        self.config = CDRAConfig.from_args(args)
        self.device = torch.device(
            f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu"
        )
        self.num_classes = _infer_num_classes(data, args)

        self.final_client_ids = None
        self.global_weights = None
        self.classwise_weights = None
        self.class_diffusion_atlas = None
        self.reliability_diagnostics = {}

        self.model_payload_mb = 0.0
        self.diffusion_payload_mb = 0.0
        self.total_payload_mb = 0.0

        self._ready = False
        self._logger = StepLogger("CDRA-SERVER", self.config.verbose)

    def _client_ids(self):
        if getattr(self, "sampled_clients", None):
            return list(self.sampled_clients)

        if isinstance(self.clients, dict):
            return list(self.clients.keys())

        return list(range(len(self.clients)))

    def _get_client(self, client_id):
        if isinstance(self.clients, dict):
            return self.clients[client_id]
        return self.clients[int(client_id)]

    def _build_atoms(
        self,
        client_ids,
        payloads,
        client_size_weights,
    ) -> List[DiffusionAtom]:
        atoms: List[DiffusionAtom] = []

        for cid, payload, size_weight in zip(
            client_ids,
            payloads,
            client_size_weights,
        ):
            counts = np.asarray(
                payload["class_support_counts"],
                dtype=np.float64,
            )
            signatures = payload["class_diffusion_signatures"]

            for c, signature in signatures.items():
                support = max(float(counts[int(c)]), 0.0)
                center_mass = max(
                    float(size_weight) * support,
                    1e-12,
                )

                atoms.append(
                    DiffusionAtom(
                        client_id=int(cid),
                        cls=int(c),
                        mass=center_mass,
                        signature=np.asarray(signature, dtype=np.float64),
                    )
                )

        return atoms

    def _log_signature_diagnostics(self, client_ids):
        rows = []
        for cid in client_ids:
            client = self._get_client(cid)
            for c, diagnostic in getattr(
                client,
                "diffusion_diagnostics",
                {},
            ).items():
                row = dict(diagnostic)
                row["client_id"] = int(cid)
                row["class"] = int(c)
                rows.append(row)

        if not rows:
            return

        self._logger.log("class-diffusion diagnostics:")
        for key in ["count", "signature_norm", "mean_hop_entropy"]:
            values = np.asarray(
                [row[key] for row in rows if key in row],
                dtype=np.float64,
            )
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue

            q10, q50, q90 = np.quantile(values, [0.10, 0.50, 0.90])
            self._logger.log(
                f"  {key}: q10={q10:.4f}, "
                f"median={q50:.4f}, q90={q90:.4f}"
            )

    def aggregate(self):
        cfg = self.config
        client_ids = self._client_ids()

        self._logger.log("=" * 76)
        self._logger.log("CDRA: collecting one-shot client payloads")
        self._logger.log(
            f"ablation={cfg.ablation} | "
            f"diffusion_hops={cfg.diffusion_hops} | "
            f"distance=hellinger | "
            f"LOO={cfg.effective_leave_one_out} | "
            f"min_upload_support={cfg.min_upload_support}"
        )
        client_train_sizes = []
        model_payload_mb = 0.0

        for cid in client_ids:
            client = self._get_client(cid)

            if getattr(client, "client_id", None) is None:
                client.client_id = cid
                client._logger.prefix = f"CDRA-CLIENT-{cid}"

            if client.best_state is None:
                client.train()

            client_train_sizes.append(
                int(client.data.train_mask.sum().item())
            )
            model_payload_mb += _payload_mb(client.best_state)

        client_size_weights = _normalize_nonnegative(client_train_sizes)

        self._logger.log(
            f"client train sizes={client_train_sizes}"
        )
        self._logger.log(
            f"client size priors="
            f"{np.round(client_size_weights, 4).tolist()}"
        )
        payloads = []
        diffusion_payload_mb = 0.0

        with self._logger.step("collecting class-diffusion signatures"):
            for cid in client_ids:
                payload = self._get_client(cid).prepare_class_diffusion_payload()
                payloads.append(payload)
                diffusion_payload_mb += _payload_mb(payload)

        self.model_payload_mb = model_payload_mb
        self.diffusion_payload_mb = diffusion_payload_mb
        self.total_payload_mb = model_payload_mb + diffusion_payload_mb

        self._logger.log(f"local-model payload ≈ {model_payload_mb:.4f} MB")
        self._logger.log(
            f"class-diffusion payload ≈ {diffusion_payload_mb:.4f} MB"
        )
        self._logger.log(f"total payload ≈ {self.total_payload_mb:.4f} MB")

        self._log_signature_diagnostics(client_ids)

        client_class_counts = [
            np.asarray(
                payload["class_support_counts"],
                dtype=np.float64,
            )
            for payload in payloads
        ]

        clients_per_class = [
            int(
                sum(
                    c in payload["class_diffusion_signatures"]
                    for payload in payloads
                )
            )
            for c in range(self.num_classes)
        ]
        self._logger.log(
            f"clients uploading each class={clients_per_class}"
        )
        atoms = self._build_atoms(
            client_ids,
            payloads,
            client_size_weights,
        )
        if not atoms:
            raise RuntimeError(
                "No class-diffusion signatures were uploaded. "
                "Reduce --cdra_min_upload_support or inspect the partition."
            )

        with self._logger.step("computing global class-diffusion centers"):
            class_centers, signature_map = (
                _compute_global_class_diffusion_centers(
                    atoms,
                    self.num_classes,
                )
            )

        loo_centers = {}
        if cfg.effective_leave_one_out:
            with self._logger.step(
                "computing leave-one-client-out class-diffusion centers"
            ):
                loo_centers = _compute_leave_one_out_diffusion_centers(
                    atoms,
                    self.num_classes,
                )

            missing = sum(
                reference is None
                for reference in loo_centers.values()
            )
            self._logger.log(
                f"LOO unavailable fraction="
                f"{missing / max(len(loo_centers), 1):.3f}"
            )

        self._logger.log(
            f"class-diffusion atlas support="
            f"{len(class_centers)}/{self.num_classes} classes"
        )

        global_weights, classwise_weights, reliability_diagnostics = (
            compute_class_diffusion_reliability_weights(
                client_ids=client_ids,
                client_class_counts=client_class_counts,
                signature_map=signature_map,
                class_centers=class_centers,
                loo_centers=loo_centers,
                client_size_weights=client_size_weights,
                num_classes=self.num_classes,
                cfg=cfg,
                logger=self._logger,
            )
        )

        self.final_client_ids = list(client_ids)
        self.global_weights = global_weights
        self.classwise_weights = classwise_weights
        self.reliability_diagnostics = reliability_diagnostics

        self.class_diffusion_atlas = {
            "class_centers": class_centers,
            "diffusion_hops": int(cfg.diffusion_hops),
            "distance": "hellinger",
            "config": asdict(cfg),
        }

        self._ready = True
        self._logger.log("CDRA: aggregation complete")
        self._logger.log("=" * 76)

    @torch.no_grad()
    def _ensemble_predict_proba(self, data, mask):
        if self.final_client_ids is None or self.classwise_weights is None:
            raise RuntimeError("Call aggregate() before prediction")

        weights = torch.tensor(
            self.classwise_weights,
            dtype=torch.float32,
            device=self.device,
        )

        ensemble_probability = None

        with self._logger.step(
            "running class-diffusion reliability-weighted ensemble"
        ):
            for k, cid in enumerate(self.final_client_ids):
                client = self._get_client(cid)
                client.model.eval()

                _, output = _extract_model_outputs(client.model, data)
                probability = torch.softmax(
                    output.float()[mask],
                    dim=1,
                )

                contribution = probability * weights[k].view(1, -1)
                if ensemble_probability is None:
                    ensemble_probability = contribution
                else:
                    ensemble_probability = (
                        ensemble_probability + contribution
                    )

        return ensemble_probability / ensemble_probability.sum(
            dim=1,
            keepdim=True,
        ).clamp_min(1e-12)

    def global_evaluate(self):
        if not self._ready:
            self.aggregate()

        test_mask = self.data.test_mask
        y_true = self.data.y[test_mask].detach().cpu()

        with torch.no_grad():
            probability = self._ensemble_predict_proba(
                self.data,
                test_mask,
            ).detach().cpu()

        prediction = probability.argmax(dim=1)

        test_loss = F.nll_loss(
            torch.log(probability.clamp_min(1e-12)),
            y_true,
        )
        test_accuracy = float(
            (prediction == y_true).float().mean().item()
        )

        precision, recall, macro_f1, _ = precision_recall_fscore_support(
            y_true.numpy(),
            prediction.numpy(),
            average="macro",
            zero_division=0,
        )

        matrix = confusion_matrix(
            y_true.numpy(),
            prediction.numpy(),
            labels=list(range(self.num_classes)),
        )

        print(f"test_loss       : {test_loss.item():.4f}")
        print(f"test_acc        : {test_accuracy:.4f}")
        print(f"macro_f1        : {macro_f1:.4f}")
        print(f"macro_precision : {precision:.4f}")
        print(f"macro_recall    : {recall:.4f}")
        print(f"model_payload_mb: {self.model_payload_mb:.4f}")
        print(f"diffusion_payload_mb: {self.diffusion_payload_mb:.4f}")
        print(f"total_payload_mb: {self.total_payload_mb:.4f}")
        print(f"cdra_diffusion_hops: {self.config.diffusion_hops}")
        print(f"cdra_ablation  : {self.config.ablation}")
        print("cdra_distance   : hellinger")
        print("confusion_matrix:")
        print(matrix)

        return {
            "test_loss": float(test_loss.item()),
            "test_acc": test_accuracy,
            "macro_f1": float(macro_f1),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "model_payload_mb": float(self.model_payload_mb),
            "diffusion_payload_mb": float(self.diffusion_payload_mb),
            "total_payload_mb": float(self.total_payload_mb),
            "cdra_diffusion_hops": int(self.config.diffusion_hops),
            "cdra_ablation": self.config.ablation,
            "cdra_distance": "hellinger",
            "confusion_matrix": matrix,
        }
