"""The golden runs through the real engines (skipped where an engine cannot run)."""

import shutil

import pytest

pytest.importorskip("micropolis_world")


def test_micropolis_golden_run():
    from micropolis_world.module_globals import ENGINE_ROOT

    if shutil.which("node") is None or not (ENGINE_ROOT / "node_modules").is_dir():
        pytest.skip("the Micropolis engine needs Node and `pnpm install` in MicropolisCore")
    from fbsim_live import golden

    golden.check("micropolis")
