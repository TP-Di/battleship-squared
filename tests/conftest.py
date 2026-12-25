import pytest

from seabattle.fleet import load_config, load_fleet


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def fleet():
    return load_fleet()
