"""Reusable PyTorch training engine (no dependency on the web backend).

    from training_engine import TrainConfig, create_trainer
    trainer = create_trainer(TrainConfig(...), manifest_path, output_dir)
    summary = trainer.fit()
"""
from .config import TrainConfig
from .registry import ModelSpec, get_model, list_models, register_model
from .trainers import TrainingStopped, create_trainer, supported_tasks

__all__ = ["TrainConfig", "ModelSpec", "get_model", "list_models", "register_model",
           "create_trainer", "supported_tasks", "TrainingStopped"]
