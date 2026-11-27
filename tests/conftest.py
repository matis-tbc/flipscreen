from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def film_cfg():
    return yaml.safe_load((ROOT / "shots.yaml").read_text())


@pytest.fixture(scope="session")
def curve(film_cfg):
    from kinematics.timing import TimeCurve

    return TimeCurve.from_config(film_cfg)
