from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from sotrplib.config.config import Settings
from sotrplib.sifter.map_matching import MapMatchSummary


def test_transient_selection_is_opt_in():
    runner = Settings().to_runner()
    assert runner.map_match_outputs == []


def test_direct_selection_publishes_only_confirmed_groups_above_significance_cut(
    monkeypatch,
):
    runner = Settings.model_validate(
        {
            "map_matcher": {"matcher_type": "multi_array"},
            "transient_selection": {
                "mode": "direct",
                "min_significance": 8.0,
                "queue_historical_extraction": False,
                "override_settings": {"backend_type": "postgres"},
            },
        }
    ).to_runner()
    (selection,) = runner.map_match_outputs
    assert not selection.queue_historical_extraction
    publish = AsyncMock()
    monkeypatch.setattr(selection, "publish", publish)
    selected = SimpleNamespace(confirmed=True, significance=8.0)
    low_significance = SimpleNamespace(confirmed=True, significance=7.9)
    unconfirmed = SimpleNamespace(confirmed=False, significance=20.0)

    selection.output(MapMatchSummary(groups=[low_significance, unconfirmed]))
    publish.assert_not_awaited()
    selection.output(MapMatchSummary(groups=[selected, low_significance, unconfirmed]))
    publish.assert_awaited_once_with([selected])


def test_direct_selection_requires_transactional_backend():
    settings = Settings.model_validate(
        {
            "map_matcher": {"matcher_type": "multi_array"},
            "transient_selection": {
                "mode": "direct",
                "override_settings": {"backend_type": "sqlite"},
            },
        }
    )

    with pytest.raises(ValueError, match="requires PostgreSQL or TimescaleDB"):
        settings.to_runner()
