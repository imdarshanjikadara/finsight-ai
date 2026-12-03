"""Fixtures shared by all test files."""

import pytest

from finsight.data.database import connect


@pytest.fixture
def con():
    """A fresh, empty in-memory database for each test."""
    connection = connect(":memory:")
    yield connection
    connection.close()
