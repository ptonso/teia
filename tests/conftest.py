"""Public test bootstrap: the editable install provides every import, so nothing is injected."""

from pathlib import Path

import pytest

from teia.core.config import layers


@pytest.fixture(autouse=True)
def project_layers(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Append a project root to mount its ``src/fake/conf`` the way an installed project plugin is mounted."""
    roots: list[Path] = []
    installed = layers.plugin_conf_layers
    monkeypatch.setattr(layers, "plugin_conf_layers", lambda: installed() + [layers._layer("fake", root / "src/fake/conf") for root in roots if (root / "src/fake/conf").is_dir()])
    return roots
