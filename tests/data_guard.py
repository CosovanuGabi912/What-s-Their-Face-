"""Skip tests that need the real data when it is missing or out of date, with the same message the MCP server
and scripts/validate_ingestion.py give."""

from __future__ import annotations

import pytest

from shared.data_check import data_mismatch


def require_current_data(*collections: str) -> None:
    message = data_mismatch(collections)
    if message:
        pytest.skip(message)
