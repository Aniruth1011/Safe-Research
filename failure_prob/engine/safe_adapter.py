"""Thin in-process adapter for SAFE's baselines (N3 pre-registration D1-D4), so the N3 runner can train them on the
same episodes and score them on the same in-memory test features as its own detectors.

It calls SAFE's own code: the model classes and their loss / regularization / optimizer (failure_prob/model/{indep,
lstm,embed}.py, base.py: get_model, get_optimizer, train_epoch, compute_regularization_loss), SAFE's dataset class
(failure_prob/data/utils.py: Rollout, RolloutDataset, pad_rollout_batch, class weights) and SAFE's seeding
(failure_prob/utils/random.seed_everything). Only the driver loop of failure_prob/train.py is restated here, step
for step, without Hydra's CLI, wandb or the per-epoch metric logging:

    train.py                                          here
    seed_everything(seed)                             seed_everything(seed)
    RolloutDataset(cfg, train) / DataLoader(shuffle)  the same objects
    model = get_model(cfg, D); model.to(cpu)          the same
    optimizer, lr_scheduler = model.get_optimizer()   the same
    for epoch in range(n_epochs):                     the same loop
        model.train(); model.train_epoch(opt, loader)     the same call (its wandb.log goes to a no-op stub)
        lr_scheduler.step()                               the same
        model.eval()
        if epoch % roc_every == 0 or last epoch:          eval_model_and_log builds one non-shuffled DataLoader per
            eval_model_and_log(...)                       split and iterates it; each iterator draws one number from
                                                          torch's global RNG (its base seed). That draw changes the
                                                          next epoch's shuffle, so it is replayed (replay_eval_rng);
                                                          the eval forward pass itself has no other effect (no
                                                          dropout in eval mode, no state).
    final epoch, no checkpoint selection              the same

Scoring is dump_safe_scores.py's (the script that produced C1-C3's committed seen_val scores): a non-shuffled
DataLoader over RolloutDataset(cfg, test rollouts) with cfg.model.batch_size, model(batch) per batch, trimmed to each
episode's length. Scores are SAFE's raw outputs (cumsum of sigmoids, or k-NN distances), higher = more likely to fail.

Validation: tests/test_n3.py checks on synthetic data that this loop gives exactly the scores of SAFE's unchanged
failure_prob.train.main (wandb stubbed); scripts/n3.py safe-check reproduces C1 / C3 on the real cache (CARC).
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import numpy as np

# Winner configurations (experiments/manifests/C1_safe_mlp.yaml, C1_safe_mlp_norm.yaml on akash/c1-normalized,
# C2_safe_lstm.yaml, C3_cosine_knn.yaml); everything else is SAFE's dataclass default (failure_prob/conf).
SAFE_SPECS = {
    "D1": {"model": "indep", "normalize": False,
           "model_args": {"lr": 3e-4, "lambda_reg": 1.0, "batch_size": 64, "n_epochs": 1000},
           "source": "C1 winner (experiments/manifests/C1_safe_mlp.yaml): SAFE IndepModel, raw L32"},
    "D2": {"model": "indep", "normalize": True,
           "model_args": {"lr": 1e-4, "lambda_reg": 1e-2, "batch_size": 64, "n_epochs": 1000},
           "source": "C1-norm winner (experiments/manifests/C1_safe_mlp_norm.yaml, branch akash/c1-normalized): "
                     "SAFE IndepModel, L32 z-scored with the training episodes' statistics"},
    "D3": {"model": "lstm", "normalize": False,
           "model_args": {"lr": 3e-4, "lambda_reg": 1.0, "batch_size": 64, "n_epochs": 1000},
           "source": "C2 winner (experiments/manifests/C2_safe_lstm.yaml): SAFE LstmModel, raw L32"},
    "D4": {"model": "embed", "normalize": False,
           "model_args": {"n_epochs": 1, "distance": "cosine", "topk": 10, "cumsum": True, "use_success_only": False},
           "source": "C3 winner (experiments/manifests/C3_cosine_knn.yaml): SAFE EmbedModel, cosine k-NN, raw L32, "
                     "bank = every training timestep (deterministic)"},
}
SAFE_LAYER = 32
EVAL_SPLITS = 2   # train.py evaluates every split it trains/validates on; C1-C3 had two (train, val_seen)


def _conf_classes():
    from failure_prob.conf import (Config, EmbedModelConfig, IndepModelConfig, LstmModelConfig,
                                   OpenvlaCacheDatasetConfig, TrainConfig)
    return Config, OpenvlaCacheDatasetConfig, TrainConfig, {"indep": IndepModelConfig, "lstm": LstmModelConfig,
                                                             "embed": EmbedModelConfig}


def make_cfg(detector: str, seed: int, overrides: dict | None = None):
    """SAFE's structured Config (failure_prob/conf) with the winner's model arguments, as Hydra composes
    `dataset=openvla_cache model=<m> model.<k>=<v> ...` (tests check the model group equals Hydra's compose).
    overrides: TESTS ONLY (e.g. fewer epochs); anything but the winner's settings is TEMPORARY."""
    from omegaconf import OmegaConf
    Config, DatasetConfig, TrainConfig, models = _conf_classes()
    spec = SAFE_SPECS[detector]
    model_cfg = models[spec["model"]](**{**spec["model_args"], **(overrides or {})})
    cfg = OmegaConf.structured(Config(dataset=DatasetConfig(cache_root="(in-process: N3 runner records)",
                                                            layer=SAFE_LAYER, load_to_cuda=False),
                                      model=model_cfg, train=TrainConfig(seed=int(seed), exp_name="n3")))
    return cfg


def settings(detector: str, overrides: dict | None = None) -> dict:
    """The effective model settings (SAFE defaults + winner arguments + overrides), for the config files."""
    from omegaconf import OmegaConf
    cfg = make_cfg(detector, 0, overrides)
    return {"model": OmegaConf.to_container(cfg.model, resolve=True), "roc_every": int(cfg.train.roc_every),
            "normalize": bool(SAFE_SPECS[detector]["normalize"]), "layer": SAFE_LAYER,
            "source": SAFE_SPECS[detector]["source"]}


class _NoWandb:
    """Stands in for the `wandb` module inside SAFE's BaseModel.train_epoch (it only calls wandb.log)."""

    @staticmethod
    def log(*args, **kwargs):
        return None


@contextlib.contextmanager
def no_wandb():
    import failure_prob.model.base as base
    old = base.wandb
    base.wandb = _NoWandb()
    try:
        yield
    finally:
        base.wandb = old


def make_rollouts(features, meta) -> list:
    """SAFE Rollout objects. features: per episode a float32 [T, D] array; meta: per episode a dict with
    trajectory_id, task_id, success (1 = success), task_min_step, episode_idx (as openvla_cache.load_rollouts)."""
    import torch
    from failure_prob.data.utils import Rollout
    out = []
    for x, m in zip(features, meta):
        r = Rollout(hidden_states=torch.as_tensor(np.asarray(x, np.float32)), task_suite_name="libero_10",
                    task_id=int(m["task_id"]), task_description=str(m.get("task_name", "")),
                    episode_idx=int(m.get("episode_idx", -1)), episode_success=int(m["success"]), mp4_path="",
                    task_min_step=int(m["task_min_step"]))
        r.trajectory_id = m["trajectory_id"]
        out.append(r)
    return out


class _One:
    def __len__(self):
        return 1

    def __getitem__(self, i):
        return 0


def replay_eval_rng(n_splits: int, batch_size: int) -> None:
    """The global-RNG effect of one eval_model_and_log call: one non-shuffled DataLoader iterator per split."""
    from torch.utils.data import DataLoader
    for _ in range(int(n_splits)):
        iter(DataLoader(_One(), batch_size=batch_size, shuffle=False, num_workers=0))


@dataclass
class FittedSafe:
    detector: str
    cfg: object
    model: object
    fit_info: dict = field(default_factory=dict)

    def step_scores(self, rollouts) -> list[np.ndarray]:
        """dump_safe_scores.py's scoring: per rollout, SAFE's score at every step of the full rollout (float64)."""
        import torch
        from torch.utils.data import DataLoader
        from failure_prob.data.utils import RolloutDataset
        from failure_prob.utils.torch import move_to_device
        self.model.eval()
        loader = DataLoader(RolloutDataset(self.cfg, list(rollouts), device="cpu"),
                            batch_size=self.cfg.model.batch_size, shuffle=False)
        scores, masks = [], []
        with torch.no_grad():
            for batch in loader:                       # = failure_prob.utils.routines.model_forward_dataloader
                batch = move_to_device(batch, self.model.get_device())
                scores.append(self.model(batch))
                masks.append(batch["valid_masks"])
        s = torch.cat(scores, dim=0).squeeze(-1).detach().cpu().numpy()
        lengths = torch.cat(masks, dim=0).sum(dim=-1).cpu().numpy().astype(int)
        return [s[i, :lengths[i]].astype(np.float64) for i in range(len(lengths))]


def fit(detector: str, train_rollouts, seed: int, eval_splits: int = EVAL_SPLITS, overrides: dict | None = None,
        log=print) -> FittedSafe:
    """Train one SAFE baseline for one seed exactly as failure_prob/train.py does (module docstring)."""
    import time
    import torch
    from torch.utils.data import DataLoader
    from failure_prob.data.utils import RolloutDataset
    from failure_prob.model import get_model
    from failure_prob.utils.random import seed_everything
    cfg = make_cfg(detector, seed, overrides)
    if cfg.dataset.normalize_hidden_states:
        raise ValueError("SAFE's normalize_hidden_states must stay off (it would use statistics of every split)")
    seed_everything(int(seed))
    train_ds = RolloutDataset(cfg, list(train_rollouts))
    loader = DataLoader(train_ds, batch_size=cfg.model.batch_size, shuffle=True, num_workers=0)
    input_dim = train_rollouts[0].hidden_states.shape[-1]
    t0 = time.time()
    losses = []
    with no_wandb():
        model = get_model(cfg, input_dim)
        model.to("cpu")
        optimizer, lr_scheduler = model.get_optimizer()
        n_epochs = int(cfg.model.n_epochs)
        for epoch in range(n_epochs):
            model.train()
            losses.append(float(model.train_epoch(optimizer, loader)))
            if lr_scheduler is not None:
                lr_scheduler.step()
            model.eval()
            if epoch % cfg.train.roc_every == 0 or epoch == n_epochs - 1:
                replay_eval_rng(eval_splits, cfg.model.batch_size)
            if (epoch + 1) % 100 == 0:
                log(f"{detector} seed {seed}: epoch {epoch + 1}/{n_epochs}, loss {losses[-1]:.4f} "
                    f"({time.time() - t0:.0f} s)")
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = {"epochs_run": len(losses), "final_train_loss": losses[-1] if losses else None,
            "n_train_rollouts": len(train_rollouts), "eval_rng_splits": int(eval_splits),
            "trainable_parameters": int(n_params), "selection": "final epoch (no checkpoint selection)",
            "fit_s": round(time.time() - t0, 2), "threads": torch.get_num_threads()}
    return FittedSafe(detector, cfg, model, info)
