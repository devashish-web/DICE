import math
import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from algorithm.Base import BaseClient, BaseServer


ABLATION_CHOICES = ('full', 'uniform', 'ensemble_debias')


@dataclass(frozen=True)
class DICEConfig:
    ablation: str = 'full'
    smoothing: float = 0.05
    eval_all: bool = False

    @classmethod
    def from_args(cls, args):
        cfg = cls(**{
            name: getattr(args, 'dice_' + name, getattr(cls(), name))
            for name in cls.__dataclass_fields__
        })
        if cfg.ablation not in ABLATION_CHOICES:
            raise ValueError(f'Unknown ablation: {cfg.ablation!r}')
        if not math.isfinite(cfg.smoothing) or not 0 < cfg.smoothing < 1:
            raise ValueError('dice_smoothing must be in (0, 1)')
        return cfg

def _device(args):
    return torch.device(
        f'cuda:{getattr(args, "device_id", 0)}'
        if torch.cuda.is_available() else 'cpu'
    )


def _sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def _cpu_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def _state_mib(state):
    return sum(v.numel() * v.element_size() for v in state.values()) / 1024**2


def _clear_graph_cache(model):
    for module in model.modules():
        for name in ('_cached_edge_index', '_cached_adj_t', '_cached_x', '_cached_h'):
            if hasattr(module, name):
                setattr(module, name, None)


def _output(model, data):
    output = model(data)
    if isinstance(output, (tuple, list)):
        output = output[1] if len(output) > 1 else output[0]
    if output.ndim != 2:
        raise ValueError('Expected [N, C] logits or log-probabilities')
    return output


def _correct(probability, epsilon):
    smoothed = (1 - epsilon) * probability + epsilon / probability.size(1)
    background = smoothed.mean(dim=0)
    return (smoothed.log() - background.log()).softmax(dim=1)


class DICEClient(BaseClient):

    def __init__(self, args, model, data, client_id: Optional[int] = None):
        super().__init__(args, model, data)
        self.args = args
        self.device = _device(args)
        self.model.to(self.device)
        self.data = self.data.to(self.device)
        self.client_id = client_id
        self.best_state = None
        self.last_loss = 0.0

    def train(self):
        if self.best_state is not None:
            return self.last_loss

        train_mask = self.data.train_mask.bool()
        val_mask = self.data.val_mask.bool()
        if train_mask.ndim != 1 or val_mask.ndim != 1:
            raise ValueError('Expected one-dimensional node masks')
        if (train_mask & val_mask).any():
            raise ValueError('Local training and validation masks overlap')
        test_mask = getattr(self.data, 'test_mask', None)
        if test_mask is not None and ((train_mask | val_mask) & test_mask.bool()).any():
            raise ValueError('Local test mask overlaps training or validation')
        y = self.data.y.reshape(-1).long()
        epochs = max(1, int(getattr(self.args, 'sf_local_epochs', 100)))
        every = max(1, int(getattr(self.args, 'sf_eval_every', 5)))
        use_best = bool(getattr(self.args, 'sf_use_best_ckpt', True))
        best_val, best = -1.0, None
        _clear_graph_cache(self.model)
        if train_mask.any():
            for epoch in range(epochs):
                self.model.train()
                self.optimizer.zero_grad(set_to_none=True)
                out = _output(self.model, self.data)
                loss = F.cross_entropy(out[train_mask], y[train_mask])
                loss.backward()
                self.optimizer.step()
                self.last_loss = float(loss.item())
                if use_best and val_mask.any() and ((epoch + 1) % every == 0 or epoch + 1 == epochs):
                    self.model.eval()
                    with torch.no_grad():
                        pred = _output(self.model, self.data)[val_mask].argmax(dim=-1)
                        accuracy = float((pred == y[val_mask]).float().mean().item())
                    if accuracy > best_val:
                        best_val = accuracy
                        best = _cpu_state(self.model)
        if best is not None:
            self.model.load_state_dict(best, strict=True)
        self.model.eval()
        _clear_graph_cache(self.model)
        self.best_state = _cpu_state(self.model)
        print(f'[DICE client {self.client_id}] loss={self.last_loss:.5f} | checkpoint_acc={best_val:.4f}')
        return self.last_loss

    def prepare_upload(self):
        if self.best_state is None:
            self.train()
        return {'model_state': self.best_state}


class DICEServer(BaseServer):

    def __init__(self, args, clients, model, data, logger):
        super().__init__(args, clients, model, data, logger)
        self.args = args
        self.config = DICEConfig.from_args(args)
        self.device = _device(args)
        self.data = self.data.to(self.device)
        self.num_classes = getattr(args, 'num_classes', None)
        self.final_client_ids = None
        self.model_payload_mb = 0.0
        self.total_payload_mb = 0.0
        self._states = []
        self._ready = False
        self._last_inference = {}

    def _client_ids(self):
        sampled = getattr(self, 'sampled_clients', None)
        if sampled is not None and len(sampled):
            return list(sampled)
        return list(self.clients.keys()) if isinstance(self.clients, dict) else list(range(len(self.clients)))

    def _get_client(self, cid):
        return self.clients[cid] if isinstance(self.clients, dict) else self.clients[int(cid)]

    def aggregate(self):
        if self._ready:
            return
        ids = self._client_ids()
        if not ids:
            raise RuntimeError('No participating clients')

        states = []
        for cid in ids:
            client = self._get_client(cid)
            if getattr(client, 'client_id', None) is None:
                client.client_id = cid
            packet = client.prepare_upload()
            states.append({
                k: v.detach().cpu().clone()
                for k, v in packet['model_state'].items()
            })
        self._states = states
        self.final_client_ids = ids
        self.model_payload_mb = sum(_state_mib(s) for s in states)
        self.total_payload_mb = self.model_payload_mb
        self._ready = True
        print(f'[DICE server] clients={len(ids)} | mode={self.config.ablation} | '
              f'model-only upload={self.total_payload_mb:.5f} MiB')

    @torch.no_grad()
    def _predict_modes(self, data, mask, modes):
        if not self._ready:
            self.aggregate()
        modes = tuple(dict.fromkeys(modes))
        if not modes or any(m not in ABLATION_CHOICES for m in modes):
            raise ValueError('Unknown or empty evaluation modes')
        data = data.to(self.device)
        mask = mask.to(self.device).bool()
        N = int(data.num_nodes)
        if mask.ndim != 1 or mask.numel() != N or not mask.any():
            raise ValueError('Evaluation mask must select at least one target node')

        need_raw = 'uniform' in modes or 'ensemble_debias' in modes
        need_corrected = 'full' in modes
        K = len(self._states)
        epsilon = self.config.smoothing
        self.model.to(self.device).eval()
        raw_sum = corrected_sum = None
        _sync(self.device)
        start = time.perf_counter()

        try:
            for state in self._states:
                self.model.load_state_dict(state, strict=True)
                _clear_graph_cache(self.model)
                output = _output(self.model, data).float()
                if output.size(0) != N or not torch.isfinite(output).all():
                    raise ValueError('Invalid target graph model output')
                C = output.size(1)
                if self.num_classes is not None and int(self.num_classes) != C:
                    raise ValueError('Model output dimension does not match num_classes')
                self.num_classes = C
                p = output.softmax(dim=1)

                if need_raw:
                    # All nodes are needed for ensemble-level marginal correction.
                    rows = p if 'ensemble_debias' in modes else p[mask]
                    raw_sum = rows.clone() if raw_sum is None else raw_sum.add_(rows)
                if need_corrected:
                    q = _correct(p, epsilon)[mask]
                    corrected_sum = q.clone() if corrected_sum is None else corrected_sum.add_(q)
        finally:
            _clear_graph_cache(self.model)

        predictions = {}
        if need_raw:
            raw = raw_sum / K
            if 'uniform' in modes:
                predictions['uniform'] = raw[mask] if 'ensemble_debias' in modes else raw
            if 'ensemble_debias' in modes:
                predictions['ensemble_debias'] = _correct(raw, epsilon)[mask]
        if need_corrected:
            predictions['full'] = corrected_sum / K

        _sync(self.device)
        inference_time = time.perf_counter() - start
        self._last_inference = {
            'inference_time_s': time.perf_counter() - start,
            'shared_inference': len(modes) > 1,
            'executed_models': K,
            'total_models': K,
            'clean_forward_passes': K,
            'server_model_storage_mb': self.model_payload_mb,
        }
        print(f'[DICE] Inference time: {inference_time:.4f} seconds')
        return predictions

    @torch.no_grad()
    def _ensemble_predict_proba(self, data, mask, mode=None):
        mode = self.config.ablation if mode is None else mode
        return self._predict_modes(data, mask, (mode,))[mode]

    def _metrics(self, probability, y_true, mode):
        probability = probability.detach().cpu()
        pred = probability.argmax(dim=1)
        labels = list(range(int(self.num_classes)))
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true.numpy(), pred.numpy(), labels=labels,
            average='macro', zero_division=0,
        )
        result = {
            'test_loss': float(F.nll_loss(probability.clamp_min(1e-12).log(), y_true).item()),
            'test_acc': float((pred == y_true).float().mean().item()),
            'macro_f1': float(f1),
            'macro_precision': float(precision),
            'macro_recall': float(recall),
            'model_payload_mb': self.model_payload_mb,
            'total_payload_mb': self.total_payload_mb,
            'dice_ablation': mode,
            'confusion_matrix': confusion_matrix(y_true.numpy(), pred.numpy(), labels=labels),
            **self._last_inference,
        }
        if result['shared_inference']:
            result['shared_inference_time_s'] = result.pop('inference_time_s')
        return result

    def global_evaluate(self):
        if not self._ready:
            self.aggregate()
        cfg = self.config
        modes = ABLATION_CHOICES if cfg.eval_all else (cfg.ablation,)
        mask = self.data.test_mask.bool()
        probabilities = self._predict_modes(self.data, mask, modes)
        # Ground-truth target labels are used only to report final metrics.
        y_true = self.data.y.reshape(-1)[mask].long().cpu()
        results = {m: self._metrics(probabilities[m], y_true, m) for m in modes}
        baseline = results.get('uniform')
        for mode, result in results.items():
            delta = ''
            if baseline is not None:
                result['delta_acc_vs_uniform_pp'] = 100 * (result['test_acc'] - baseline['test_acc'])
                result['delta_f1_vs_uniform_pp'] = 100 * (result['macro_f1'] - baseline['macro_f1'])
                delta = f' | delta_acc={result["delta_acc_vs_uniform_pp"]:+.2f} pp'
            print(f'[DICE {mode}] acc={result["test_acc"]:.4f} | F1={result["macro_f1"]:.4f}'
                  f'{delta} | upload={self.total_payload_mb:.5f} MiB')
        main = dict(results[cfg.ablation])
        if cfg.eval_all:
            main['ablation_results'] = results
        return main
