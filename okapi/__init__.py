"""
OKAPI: Genetic Programming for Ensemble Model Fusion

OKAPI is a Python library that uses genetic programming to evolve optimal
ensembles of machine learning models for classification tasks. It combines
the predictions of multiple models into a single, more accurate prediction
by evolving tree structures representing different fusion strategies.

Key components:
- Tree-based representation of ensemble models
- Evolution through crossover and mutation operations
- Support for different fusion operations (mean, min, max, weighted mean)
- Multiple backend options (NumPy, PyTorch)
- Pareto optimization for balancing model complexity and performance
"""

import os
import sys
from importlib.metadata import PackageNotFoundError, version

from loguru import logger

try:
    __version__ = version("okapi")
except PackageNotFoundError:
    __version__ = "2.1.0"

# Configure loguru logger (WARNING by default to avoid inner-loop overhead; override via OKAPI_LOG_LEVEL)
log_level = os.environ.get("OKAPI_LOG_LEVEL", "WARNING")
logger.remove()  # Remove default handler
logger.add(sys.stderr, level=log_level)


from okapi.islands import HeterogeneousIslandOkapi  # noqa: E402
from okapi.okapi import Okapi  # noqa: E402
from okapi.selection import select_pareto_1se  # noqa: E402

__all__ = ["HeterogeneousIslandOkapi", "Okapi", "__version__", "select_pareto_1se"]

logger.trace(f"{Okapi}")
