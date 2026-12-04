# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import json
import logging
import os
import pprint
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import hydra
import pytorch_lightning as pl
from hydra.core.hydra_config import HydraConfig
from hydra.utils import get_original_cwd, instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

from emg2qwerty import transforms, utils
from emg2qwerty.transforms import Transform

log = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="../config", config_name="base")
def main(config: DictConfig):
    log.info(f"\nConfig:\n{OmegaConf.to_yaml(config)}")

    # Add working dir to PYTHONPATH
    working_dir = get_original_cwd()
    python_paths = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if working_dir not in python_paths:
        python_paths.append(working_dir)
        os.environ["PYTHONPATH"] = os.pathsep.join(python_paths)

    # Seed for determinism. This seeds torch, numpy and python random modules
    # taking global rank into account (for multi-process distributed setting).
    # Additionally, this auto-adds a worker_init_fn to train_dataloader that
    # initializes the seed taking worker_id into account per dataloading worker
    # (see `pl_worker_init_fn()`).
    pl.seed_everything(config.seed, workers=True)

    # Helper to instantiate full paths for dataset sessions
    def _full_session_paths(dataset: ListConfig) -> list[Path]:
        sessions = [session["session"] for session in dataset]
        return [
            Path(config.dataset.root).joinpath(f"{session}.hdf5")
            for session in sessions
        ]

    # Helper to instantiate transforms
    def _build_transform(configs: Sequence[DictConfig]) -> Transform[Any, Any]:
        return transforms.Compose([instantiate(cfg) for cfg in configs])

    # Instantiate LightningModule
    log.info(f"Instantiating LightningModule {config.module}")
    module = instantiate(
        config.module,
        optimizer=config.optimizer,
        lr_scheduler=config.lr_scheduler,
        decoder=config.decoder,
        _recursive_=False,
    )
    if config.checkpoint is not None:
        log.info(f"Loading module from checkpoint {config.checkpoint}")
        module = module.load_from_checkpoint(
            config.checkpoint,
            optimizer=config.optimizer,
            lr_scheduler=config.lr_scheduler,
            decoder=config.decoder,
        )

    # Optionally change a Transformer's chunked inference (in frames) for evaluation,
    # e.g. to keep a causal model's attention span within the training window length.
    chunk_overrides = {
        "max_chunk": config.get("test_max_chunk"),
        "chunk_context": config.get("test_chunk_context"),
    }
    for attr, value in chunk_overrides.items():
        if value is None:
            continue
        if config.train:
            raise ValueError(f"test_{attr} is for evaluation only; set train=False")
        if not hasattr(getattr(module, "encoder", None), attr):
            raise ValueError(f"test_{attr} requires a Transformer encoder")
        log.info(f"Overriding encoder.{attr} = {value} for evaluation")
        setattr(module.encoder, attr, value)

    # Instantiate LightningDataModule
    log.info(f"Instantiating LightningDataModule {config.datamodule}")
    datamodule = instantiate(
        config.datamodule,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        # For the data-efficiency study: optionally train on only the first k
        # training sessions (nested subsets: 2 ⊂ 4 ⊂ 8 ⊂ 16). Val/test unchanged.
        train_sessions=_full_session_paths(config.dataset.train)[
            : config.get("num_train_sessions", None)
        ],
        val_sessions=_full_session_paths(config.dataset.val),
        test_sessions=_full_session_paths(config.dataset.test),
        train_transform=_build_transform(config.transforms.train),
        val_transform=_build_transform(config.transforms.val),
        test_transform=_build_transform(config.transforms.test),
        _convert_="object",
    )

    # Instantiate callbacks
    callback_configs = config.get("callbacks", [])
    callbacks = [instantiate(cfg) for cfg in callback_configs]

    # Hydra does not chdir into the run directory (hydra.job.chdir is unset),
    # so resolve the run's output directory explicitly.
    run_dir = Path(HydraConfig.get().runtime.output_dir)

    # Loggers: TensorBoard for live monitoring, CSV for paper figures. Each
    # (re)start of a run gets a new version_N folder, so resuming after a Spot
    # VM preemption never overwrites earlier epochs' logs.
    loggers = [
        pl.loggers.TensorBoardLogger(save_dir=run_dir, name="tb"),
        pl.loggers.CSVLogger(save_dir=run_dir, name="csv"),
    ]

    # Initialize trainer
    trainer = pl.Trainer(
        **config.trainer,
        callbacks=callbacks,
        logger=loggers,
    )

    num_params = sum(p.numel() for p in module.parameters())
    num_trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    log.info(f"Model parameters: {num_params:,} ({num_trainable:,} trainable)")
    fit_start = time.time()

    if config.train:
        # Check if a past checkpoint exists to resume training from
        checkpoint_dir = run_dir.joinpath("checkpoints")
        resume_from_checkpoint = utils.get_last_checkpoint(checkpoint_dir)
        if resume_from_checkpoint is not None:
            log.info(f"Resuming training from checkpoint {resume_from_checkpoint}")

        # Train
        trainer.fit(module, datamodule, ckpt_path=resume_from_checkpoint)

        # Load best checkpoint
        module = module.load_from_checkpoint(
            trainer.checkpoint_callback.best_model_path
        )

    # Validate and test on the best checkpoint (if training), or on the
    # loaded `config.checkpoint` (otherwise)
    # skip_validation: test-only evaluation (e.g. slow beam-search decoding).
    val_metrics = (
        [{}] if config.get("skip_validation", False)
        else trainer.validate(module, datamodule)
    )
    if config.get("save_test_predictions", False):
        module.prediction_log = []
    test_metrics = trainer.test(module, datamodule)
    if getattr(module, "prediction_log", None) is not None:
        with open(run_dir / "test_predictions.json", "w") as f:
            json.dump(module.prediction_log, f)

    results = {
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "best_checkpoint": trainer.checkpoint_callback.best_model_path,
        "num_params": num_params,
        "num_trainable_params": num_trainable,
        "wall_time_sec": time.time() - fit_start,
        "epochs_completed": trainer.current_epoch,
        "overrides": list(HydraConfig.get().overrides.task),
    }
    pprint.pprint(results, sort_dicts=False)

    # Machine-readable results for building the paper's potential tables.
    with open(run_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)


if __name__ == "__main__":
    OmegaConf.register_new_resolver("cpus_per_task", utils.cpus_per_task)
    main()
