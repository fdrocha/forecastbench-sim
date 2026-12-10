"""gen-micropolis helpers that need no engine."""

import json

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


def _fake_run(seeds, failed):
    from micropolis_world import module_globals as g
    from micropolis_world.binary_questions import QUESTION_IDS
    from micropolis_world.live import WorldRun

    run = WorldRun(trunk_log=[{"tick": 0}], trunk_events=[], game_level=0, seeds=list(seeds))
    for h in (10, 20):
        run.answers[h] = [None if i in failed else {q: i % 2 == 0 for q in QUESTION_IDS} for i in range(len(seeds))]
        run.values[h] = {m: [None if i in failed else i for i in range(len(seeds))] for m in g.METRICS}
    run.series = [None if i in failed else {} for i in range(len(seeds))]
    run.failed = {i: "ValueError: boom" for i in failed}
    return run


@pytest.mark.parametrize(("failed", "status"), [(set(), "done"), ({1}, "done"), ({1, 2}, "rejected"),
                                                ({0, 1, 2, 3}, "rejected")])
def test_failed_continuations_are_counted_one_by_one(monkeypatch, failed, status):
    import micropolis_world.live
    import micropolis_world.report
    from fbsim_live.context import JobContext

    monkeypatch.setattr(micropolis_world.live, "run_world", lambda *a, **k: _fake_run(a[6], failed))
    monkeypatch.setattr(micropolis_world.report, "render_world_report", lambda *a, **k: "report")
    ctx = JobContext.__new__(JobContext)
    object.__setattr__(ctx, "key", b"k" * 32)
    params = {"world_id": "w_x", "snapshot_turn": 100,
              "key": {"city": "kobe", "disasters": True, "game_level": 0, "trunk_seed": 5},
              "settings": {"horizons": [10, 20], "n_continuations": 4, "templates": ["micropolis.A1",
                           "micropolis.cityPop"], "interventions": [], "report": {}}}
    files, fields = gm.build_world(ctx, params, 1, {"max_failed_continuations_share": 0.3})
    assert fields["status"] == status and fields["n_failed"] == len(failed)
    if len(failed) == 4:
        assert files == {}
        return
    ok = [i for i in range(4) if i not in failed]
    res = [json.loads(line) for line in files["resolutions.jsonl"].decode().splitlines()]
    pop = next(r for r in res if r["summary"])
    assert pop["n"] == len(ok) and pop["outcomes"] == ok
    assert pop["continuations"] == (ok if failed else None)
    arm = json.loads(files["arms.jsonl"])
    assert arm["n"] == len(ok) and [f["index"] for f in arm["failed"]] == sorted(failed)


def test_seeds_in_text_matches_whole_numbers_only():
    text = "Population 31918374651 on 2027-01-01; funds 1,918,374,651 (that is, the seed); seed 771023485."
    assert gm.seeds_in_text(text, [1918374651, 771023485, 42, 31918]) == [771023485, 1918374651]
    assert gm.seeds_in_text("x19183746510", [1918374651]) == []
    assert gm.seeds_in_text("year 42", [42]) == []  # below MIN_TRUNK_SEED: not checked


def test_a_world_that_raises_gets_a_failed_manifest(tmp_path, monkeypatch, capsys):
    from fbsim_live.context import JobContext
    from fbsim_live.envs import load_env_config
    from fbsim_live.storage import LocalStorage

    def boom(*a, **k):
        raise ValueError("engine fell over")

    monkeypatch.setattr(gm, "build_world", boom)
    ctx = JobContext(job=gm.JOB, env=load_env_config("local"), commit="abc", dirty=False, _key=b"k" * 32,
                     buckets={"private": LocalStorage(tmp_path), "public": LocalStorage(tmp_path / "pub")})
    params = {"world_id": "w_x", "key": {"city": "kobe"}}
    m = gm.gen_world(ctx, params, "2027-01-01", "sha", 1, {})
    assert m["status"] == "failed" and m["failure"] == "ValueError: engine fell over" and m["outputs"] == []
    assert json.loads((tmp_path / "bank/w_x/manifest.json").read_text())["resources"]["wall_s"] >= 0
    assert "FBS_FAILED job=gen-micropolis env=local task=0/1 world w_x (kobe): ValueError" in capsys.readouterr().err
