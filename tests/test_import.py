"""Smoke checks for the installed package and its foundational modules."""

from importlib import import_module
from types import ModuleType

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "caliber_id",
        "caliber_id.audio",
        "caliber_id.features",
        "caliber_id.training",
        "caliber_id.prediction",
    ],
)
def test_package_import(module_name: str) -> None:
    """The editable installation must expose each module without running a pipeline."""
    assert isinstance(import_module(module_name), ModuleType)
