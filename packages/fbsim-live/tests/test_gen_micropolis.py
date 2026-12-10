"""gen-micropolis helpers that need no engine."""

import pytest

pytest.importorskip("micropolis_world")

from fbsim_live.jobs import gen_micropolis as gm


def test_seeds_are_distinct_31_bit_and_stable():
    a = gm.continuation_seeds(1918374651, 1200, "base", 2000)
    assert a == gm.continuation_seeds(1918374651, 1200, "base", 2000)
    assert len(set(a)) == 2000 and all(0 <= s < 2**31 for s in a)
    assert a[:10] == gm.continuation_seeds(1918374651, 1200, "base", 10)
    assert a != gm.continuation_seeds(1918374651, 1201, "base", 2000)


def test_report_settings():
    assert gm.report_settings({})["history_freq"] == 24
    with pytest.raises(gm.GenMicropolisError, match="unknown keys"):
        gm.report_settings({"history": 3})
    with pytest.raises(gm.GenMicropolisError, match="variant"):
        gm.report_settings({"variant": "snapshot"})


def test_candidate_templates():
    all_t = gm.candidate_templates("all", censor_funds=True)
    ids = [t["template_id"] for t in all_t]
    assert len(ids) == len(set(ids)) == 25 + 5
    assert "micropolis.A25" in ids and "micropolis.totalFunds" not in ids
    assert "micropolis.totalFunds" in {t["template_id"] for t in gm.candidate_templates("all", censor_funds=False)}
    assert [t["template_id"] for t in gm.candidate_templates(["micropolis.A3"], True)] == ["micropolis.A3"]
    with pytest.raises(gm.GenMicropolisError, match="unknown template"):
        gm.candidate_templates(["micropolis.B3"], True)


def test_question_text_fills_the_turn():
    t = {"type": "numeric", "text": "What will the population be at turn {resolution_turn}?"}
    assert gm.question_text(t, 1344) == "What will the population be at turn 1344?"
    b = next(t for t in gm.candidate_templates("all", True) if t["type"] == "binary")
    assert "{" not in gm.question_text(b, 1344)
