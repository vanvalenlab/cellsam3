"""
Wandb logger for SAM3 trainer.

Follows the same interface as SAM3's TensorBoardLogger.
"""

import logging
import wandb
from typing import Dict, Any, Optional, Union
from numpy import ndarray
from torch import Tensor
from sam3.train.utils.train_utils import get_machine_local_and_dist_rank

Scalar = Union[Tensor, ndarray, int, float]


class WandbLogger:
    """
    Wandb logger compatible with SAM3's Logger class.

    Usage in Hydra config:
        logging:
            wandb_writer:
                _target_: wandb_logger.WandbLogger
                project: cellsam3
                name: wholecell_v1
                config: ${trainer}
    """

    def __init__(
        self,
        project: str,
        name: Optional[str] = None,
        entity: Optional[str] = None,
        config: Optional[Dict[str, Any]] = None,
        tags: Optional[list] = None,
        notes: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize Wandb logger.

        Args:
            project: Wandb project name
            name: Run name
            entity: Wandb entity (team name)
            config: Configuration dict to log
            tags: List of tags for the run
            notes: Notes about the run
            **kwargs: Additional wandb.init() arguments
        """
        _, self._rank = get_machine_local_and_dist_rank()
        self._writer = None

        # Only initialize wandb on rank 0
        if self._rank == 0:
            logging.info(f"Initializing Wandb logging: project={project}, name={name}")
            self._writer = wandb.init(
                project=project,
                name=name,
                entity=entity,
                config=config,
                tags=tags,
                notes=notes,
                **kwargs
            )


            logging.info(f"✓ Wandb run initialized: {wandb.run.url}")
        else:
            logging.debug(f"Not initializing Wandb on rank {self._rank}")

    @property
    def writer(self):
        return self._writer

    def log_dict(self, payload: Dict[str, Scalar], step: int) -> None:
        """
        Log multiple scalar values to Wandb.

        Args:
            payload: Dictionary of metric names and values
            step: Training step number
        """
        if not self._writer:
            return

        # Convert tensors to Python scalars
        logged_payload = {}
        for k, v in payload.items():
            if isinstance(v, Tensor):
                logged_payload[k] = v.item() if v.numel() == 1 else v.detach().cpu().numpy()
            elif isinstance(v, ndarray):
                logged_payload[k] = v.item() if v.size == 1 else v
            else:
                logged_payload[k] = v

        wandb.log(logged_payload, step=step)

    def log(self, name: str, data: Scalar, step: int) -> None:
        """
        Log a single scalar value to Wandb.

        Args:
            name: Metric name
            data: Scalar value
            step: Training step number
        """
        if not self._writer:
            return

        # Convert tensor to Python scalar
        if isinstance(data, Tensor):
            data = data.item() if data.numel() == 1 else data.detach().cpu().numpy()
        elif isinstance(data, ndarray):
            data = data.item() if data.size == 1 else data

        wandb.log({name: data}, step=step)

    def log_hparams(self, hparams: Dict[str, Scalar], metrics: Dict[str, Scalar]) -> None:
        """
        Log hyperparameters to Wandb.

        Args:
            hparams: Hyperparameter dict
            metrics: Metrics dict
        """
        if not self._writer:
            return

        # Wandb automatically logs config on init, but we can update it
        wandb.config.update(hparams, allow_val_change=True)

    def finish(self):
        """Finish the Wandb run"""
        if self._writer:
            wandb.finish()


def make_wandb_logger(
    project: str,
    name: Optional[str] = None,
    entity: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    **kwargs
) -> WandbLogger:
    """
    Factory function for creating Wandb logger (mirrors make_tensorboard_logger).

    Usage in config:
        wandb_writer:
            _target_: wandb_logger.make_wandb_logger
            project: cellsam3
            name: wholecell_v1
    """
    return WandbLogger(
        project=project,
        name=name,
        entity=entity,
        config=config,
        **kwargs
    )


class ExtendedLogger:
    """
    Extended logger that supports both TensorBoard and Wandb.

    Drop-in replacement for SAM3's Logger class.
    """

    def __init__(self, logging_conf):
        from hydra.utils import instantiate
        from sam3.train.utils.logger import TensorBoardLogger

        # TensorBoard logger - may be already instantiated by Hydra or a config dict
        tb_config = logging_conf.tensorboard_writer
        if isinstance(tb_config, TensorBoardLogger):
            # Already instantiated by Hydra
            self.tb_logger = tb_config
        elif tb_config:
            # Config dict - need to instantiate
            self.tb_logger = instantiate(tb_config)
        else:
            self.tb_logger = None

        # Wandb logger - may be already instantiated by Hydra or a config dict
        wandb_config = getattr(logging_conf, 'wandb_writer', None)
        if isinstance(wandb_config, WandbLogger):
            # Already instantiated by Hydra
            self.wandb_logger = wandb_config
        elif wandb_config:
            # Config dict - need to instantiate
            self.wandb_logger = instantiate(wandb_config)
        else:
            self.wandb_logger = None

        if self.wandb_logger:
            logging.info("✓ Wandb logging enabled")
        if self.tb_logger:
            logging.info("✓ TensorBoard logging enabled")

    def log_dict(self, payload: Dict[str, Scalar], step: int) -> None:
        """Log to both TensorBoard and Wandb"""
        if self.tb_logger:
            self.tb_logger.log_dict(payload, step)
        if self.wandb_logger:
            self.wandb_logger.log_dict(payload, step)

    def log(self, name: str, data: Scalar, step: int) -> None:
        """Log to both TensorBoard and Wandb"""
        if self.tb_logger:
            self.tb_logger.log(name, data, step)
        if self.wandb_logger:
            self.wandb_logger.log(name, data, step)

    def log_hparams(
        self, hparams: Dict[str, Scalar], meters: Dict[str, Scalar]
    ) -> None:
        """Log to both TensorBoard and Wandb"""
        if self.tb_logger:
            self.tb_logger.log_hparams(hparams, meters)
        if self.wandb_logger:
            self.wandb_logger.log_hparams(hparams, meters)
