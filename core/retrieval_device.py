"""Hardware compatibility checks for PyTorch retrieval models."""

import logging

logger = logging.getLogger(__name__)


def can_use_torch_cuda() -> bool:
    """Return whether CUDA is eligible and available in PyTorch."""
    try:
        from engine.hardware import can_use_cuda

        if not can_use_cuda():
            return False

        import torch

        return bool(torch.cuda.is_available())

    except Exception:
        logger.debug(
            "PyTorch CUDA compatibility check failed; using CPU",
            exc_info=True,
        )
        return False