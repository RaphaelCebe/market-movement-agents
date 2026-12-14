import json

import pytest

from mma.config import DATA_DIR, SETTINGS
from mma.data import db
from mma.detection.market_data import MarketData


@pytest.fixture(scope="session")
def md():
    return MarketData(db.connect(SETTINGS.db_path))


@pytest.fixture(scope="session")
def cases():
    return json.loads((DATA_DIR / "eval" / "cases.json").read_text())
