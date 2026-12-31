"""Shared pytest fixtures for OKAPI tests."""

import pytest

from okapi.backend.backend import Backend
from okapi.globals import postprocessing_function, set_postprocessing_function


@pytest.fixture(autouse=True)
def _restore_global_okapi_state():
    """Keep process-global backend and postprocessing isolated to each test."""
    prev_backend = Backend.get_backend()
    prev_pf = postprocessing_function._postprocessing_function
    try:
        yield
    finally:
        Backend._current_backend = prev_backend
        set_postprocessing_function(prev_pf)
