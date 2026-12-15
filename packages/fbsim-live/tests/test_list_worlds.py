"""list-worlds end to end against a local folder."""

import copy
import json

import pytest
from fbsim_live import worlds
from fbsim_live.context import JobContext
from fbsim_live.envs import load_env_config
from fbsim_live.jobs.list_worlds import (
    ListWorldsError,
    compute_ids,
    list_worlds,
    record_in_ledger,
    upload_round_config,
)
from fbsim_live.roundcfg import RoundConfigError, parse_round_config
from fbsim_live.storage import Conflict, LocalStorage

K = bytes(range(32))
D1, D2 = "2027-02-14", "2027-06-06"

CONFIG = {
    "schema_version": 1,
    "round": D1,
    "forecast_due_date": D1,
    "seed": 5520918374465530921,
    "defaults": {"micropolis": {
        "snapshot_turn": 1200, "horizons": [144, 240, 336, 480], "n_continuations": 1000, "templates": "all",
        "interventions": [], "report": {"variant": "default", "history_freq": 24, "census": True, "censor_funds": True},
    }},
    "worlds": [
        {"simulator": "micropolis", "role": "primary", "city": "kobe", "disasters": True, "game_level": 1, "trunk_seed": 1918374651},
        {"simulator": "micropolis", "role": "primary", "city": "kyoto", "disasters": True, "game_level": 0, "trunk_seed": 771023485},
        {"simulator": "micropolis", "role": "spare", "city": "haight", "disasters": True, "game_level": 2, "trunk_seed": 1301947265, "snapshot_turn": 1440},
    ],
}


def setup(tmp_path, cfg, d=D1):
    """A context whose private bucket is tmp_path, holding cfg as round D's round.json."""
    (tmp_path / "rounds" / d).mkdir(parents=True, exist_ok=True)
    (tmp_path / "rounds" / d / "round.json").write_text(json.dumps(cfg))
    return JobContext(job="list-worlds", env=load_env_config("local"), commit="abc123", dirty=False, _key=K,
                      buckets={"private": LocalStorage(tmp_path), "public": LocalStorage(tmp_path / "unused")})


def run(ctx, d=D1):
    return list_worlds(ctx, d)


def read(tmp_path, path):
    return json.loads((tmp_path / path).read_text())


def round2(**world0):
    """Round D2 reusing kobe's trunk with world0's overrides."""
    cfg = copy.deepcopy(CONFIG)
    cfg["round"] = cfg["forecast_due_date"] = D2
    cfg["worlds"] = [dict(cfg["worlds"][0], **world0)]
    return cfg


def test_happy_path(tmp_path):
    s = setup(tmp_path, CONFIG)
    m = run(s)
    assert m["status"] == "done" and m["counts"] == {"micropolis/primary": 2, "micropolis/spare": 1}
    ids = [json.loads(line) for line in (tmp_path / "rounds" / D1 / "world_ids.jsonl").read_text().splitlines()]
    assert len(ids) == 3 and all(i.startswith("w_") for i in ids)
    p = read(tmp_path, f"bank/{ids[2]}/world_params.json")
    assert p["role"] == "spare" and p["order"] == 2 and p["snapshot_turn"] == 1440 and p["key"]["snapshot_turn"] == 1440
    assert p["key"]["trunk_seed"] == 1301947265 and "trunk_seed" not in p["settings"]
    ledger = read(tmp_path, f"trunks/{p['trunk_id']}.json")
    assert ledger["key"]["kind"] == "trunk" and "snapshot_turn" not in ledger["key"]
    assert ledger["uses"][0]["max_resolution_turn"] == 1440 + 480
    assert read(tmp_path, f"rounds/{D1}/manifests/list-worlds.json")["config_sha256"]


def test_rerun_is_idempotent(tmp_path):
    s = setup(tmp_path, CONFIG)
    run(s)
    before = {p: p.read_bytes() for p in tmp_path.rglob("*.json*") if "manifests" not in p.parts}
    run(s)
    assert before == {p: p.read_bytes() for p in tmp_path.rglob("*.json*") if "manifests" not in p.parts}


def test_rerun_after_crash(tmp_path, monkeypatch):
    s = setup(tmp_path, CONFIG)
    import fbsim_live.jobs.list_worlds as lw

    real, calls = lw.write_once, []

    def crash_on_second(*a, **k):
        calls.append(1)
        if len(calls) == 2:
            raise Conflict("simulated crash")
        return real(*a, **k)

    monkeypatch.setattr(lw, "write_once", crash_on_second)
    with pytest.raises(ListWorldsError):
        run(s)
    assert read(tmp_path, f"rounds/{D1}/manifests/list-worlds.json")["status"] == "failed"
    monkeypatch.setattr(lw, "write_once", real)
    assert run(s)["status"] == "done"


def test_config_change_after_listing(tmp_path):
    s = setup(tmp_path, CONFIG)
    run(s)
    cfg = copy.deepcopy(CONFIG)
    cfg["worlds"][0]["trunk_seed"] = 5
    setup(tmp_path, cfg)
    with pytest.raises(ListWorldsError, match="must not change"):
        run(s)


def test_same_trunk_in_one_round(tmp_path):
    cfg = copy.deepcopy(CONFIG)
    cfg["worlds"][2] = dict(cfg["worlds"][0], role="spare", snapshot_turn=2400)
    s = setup(tmp_path, cfg)
    with pytest.raises(ListWorldsError, match=r"worlds \[0, 2\] share a trunk"):
        run(s)
    assert not (tmp_path / "bank").exists() and not (tmp_path / "trunks").exists()


@pytest.mark.parametrize("snapshot", [1201, 1500, 1680])
def test_trunk_reuse_too_early(tmp_path, snapshot):
    s = setup(tmp_path, CONFIG)
    run(s)
    setup(tmp_path, round2(snapshot_turn=snapshot), D2)
    with pytest.raises(ListWorldsError, match="is not after turn 1680"):
        run(s, D2)
    assert not (tmp_path / "rounds" / D2 / "world_ids.jsonl").exists()


def test_trunk_reuse_allowed_after_last_resolution(tmp_path):
    s = setup(tmp_path, CONFIG)
    run(s)
    setup(tmp_path, round2(snapshot_turn=1681), D2)
    run(s, D2)
    p = read(tmp_path, f"bank/{json.loads((tmp_path / 'rounds' / D2 / 'world_ids.jsonl').read_text())}/world_params.json")
    uses = read(tmp_path, f"trunks/{p['trunk_id']}.json")["uses"]
    assert [(u["round"], u["snapshot_turn"], u["max_resolution_turn"]) for u in uses] == [(D1, 1200, 1680), (D2, 1681, 2161)]
    # and a third use must come after the second
    cfg3 = round2(snapshot_turn=2000)
    cfg3["round"] = cfg3["forecast_due_date"] = "2027-09-01"
    setup(tmp_path, cfg3, "2027-09-01")
    with pytest.raises(ListWorldsError, match="is not after turn 2161"):
        run(s, "2027-09-01")


def test_same_world_in_another_round(tmp_path):
    s = setup(tmp_path, CONFIG)
    run(s)
    setup(tmp_path, round2(), D2)
    with pytest.raises(ListWorldsError, match="already listed for round 2027-02-14"):
        run(s, D2)


def test_concurrent_ledger_update(tmp_path):
    s = setup(tmp_path, CONFIG)
    s = s.private
    it = compute_ids(parse_round_config(CONFIG, D1), K)[0]
    real_read = s.read

    def racing_read(path):
        got = real_read(path)
        if path.startswith("trunks/") and got is None:
            (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
            (tmp_path / path).write_text('{"uses": []}')  # another run created it meanwhile
        return got

    s.read = racing_read
    with pytest.raises(Conflict):
        record_in_ledger(s, it, D1, "now")


@pytest.mark.parametrize("change, match", [
    (lambda c: c["worlds"][0].update(city="atlantis"), "unknown Micropolis city"),
    (lambda c: c["worlds"][0].update(trunk_seed=2**31), "trunk_seed"),
    (lambda c: c["worlds"][0].update(trunk_seed=999_999), "trunk_seed"),
    (lambda c: c["worlds"][0].update(colour="red"), "unknown fields"),
    (lambda c: c["worlds"][0].pop("game_level"), "missing fields"),
    (lambda c: c["worlds"][0].update(simulator="freeciv"), "not supported yet"),
    (lambda c: c["worlds"][0].update(role="backup"), "role"),
    (lambda c: c["worlds"][0].update(horizons=[]), "horizons"),
    (lambda c: c["worlds"][0].update(horizons=[24, 48]), "at least 48"),
    (lambda c: c["defaults"]["micropolis"].update(trunk_seed=1), "per world"),
    (lambda c: c.update(round="2027-02-15"), "rounds/2027-02-14"),
    (lambda c: [w.update(role="spare") for w in c["worlds"]], "no primary"),
])
def test_bad_configs(change, match):
    cfg = copy.deepcopy(CONFIG)
    change(cfg)
    with pytest.raises(RoundConfigError, match=match):
        parse_round_config(cfg, D1)


def test_upload_round_config(tmp_path):
    storage = LocalStorage(tmp_path)
    data = json.dumps(CONFIG).encode()
    assert upload_round_config(storage, D1, data).startswith("uploaded")
    assert upload_round_config(storage, D1, data).endswith("is already this file")
    changed = json.dumps(dict(CONFIG, seed=1)).encode()
    assert upload_round_config(storage, D1, changed).startswith("replaced")  # allowed before list-worlds ran
    with pytest.raises(RoundConfigError, match="round is"):
        upload_round_config(storage, D2, data)
    ctx = setup(tmp_path, json.loads(changed))
    run(ctx)
    with pytest.raises(ListWorldsError, match="already run"):
        upload_round_config(storage, D1, data)


KYOTO_42 = {"city": "kyoto", "disasters": True, "game_level": 0, "trunk_seed": 42}  # a paper trunk


def test_list_worlds_rejects_a_paper_trunk(tmp_path, monkeypatch):
    monkeypatch.setattr(worlds, "MIN_TRUNK_SEED", 1)  # the explicit list must hold without the seed threshold
    cfg = copy.deepcopy(CONFIG)
    cfg["worlds"][1].update(KYOTO_42, snapshot_turn=2400)
    with pytest.raises(ListWorldsError, match=r"worlds\[1\] .*published paper used"):
        run(setup(tmp_path, cfg))
    assert not (tmp_path / "bank").exists() and not (tmp_path / "trunks").exists()


def test_list_worlds_allows_a_near_miss(tmp_path, monkeypatch):
    monkeypatch.setattr(worlds, "MIN_TRUNK_SEED", 1)
    cfg = copy.deepcopy(CONFIG)
    cfg["worlds"][1].update(KYOTO_42, trunk_seed=43)
    assert run(setup(tmp_path, cfg))["status"] == "done"
