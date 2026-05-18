"""Tests for MT5Bridge — soft import, never requires real MT5."""

from __future__ import annotations

import pytest

from live.mt5_adapters import MT5Bridge, MT5Connection, HAS_MT5


def test_module_imports_without_mt5():
    # Whether or not the package is installed, the module imported.
    assert isinstance(HAS_MT5, bool)


@pytest.mark.skipif(HAS_MT5, reason="real MT5 installed; this test is for the no-MT5 path")
def test_methods_raise_clear_error_without_mt5():
    bridge = MT5Bridge(MT5Connection(login=0, server="x", password="y"))
    with pytest.raises(RuntimeError, match="MetaTrader5"):
        bridge.initialize()
    with pytest.raises(RuntimeError, match="MetaTrader5"):
        bridge.position_reader()
