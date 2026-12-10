"""Environments, runners and the fbs CLI."""

import json

import pytest
from fbsim_live import cli, context
from fbsim_live.envs import Env, EnvError, check_allowed, load_env_config
from fbsim_live.registry import Job, load_jobs
from fbsim_live.runners import cloud_request, run_here

D = "2027-02-14"
DEV = Env(name="dev", kind="gcp", buckets={"private": "p", "public": "q"}, project="proj", region="us-central1",
          id_key_secret="s", service_account="sa", image_repo="repo")
CONFIG = {
    "schema_version": 1, "round": D, "forecast_due_date": D, "seed": 1,
    "defaults": {"micropolis": {"snapshot_turn": 1200, "horizons": [144], "n_continuations": 10, "templates": "all",
                                "interventions": [], "report": {}}},
    "worlds": [{"simulator": "micropolis", "role": "primary", "city": "kobe", "disasters": True, "game_level": 1,
                "trunk_seed": 7_000_007}],
}


def test_envs(tmp_path):
    none = tmp_path / "none.toml"
    local = load_env_config("local", private=none)
    assert local.is_local and local.buckets == {"private": "fbs-private", "public": "fbs-public"}
    with pytest.raises(EnvError, match="not set up yet"):  # the committed file holds no real dev values
        load_env_config("dev", private=none)
    with pytest.raises(EnvError, match="unknown environment"):
        load_env_config("staging", private=none)


def test_private_envs_file_overrides(tmp_path, monkeypatch):
    private = tmp_path / "envs.toml"
    private.write_text('[dev]\nproject = "p"\nbuckets = { private = "a", public = "b" }\n'
                       'id_key_secret = "s"\nservice_account = "sa"\nimage_repo = "r"\n')
    dev = load_env_config("dev", private=private)
    assert (dev.kind, dev.project, dev.region, dev.buckets["private"]) == ("gcp", "p", "us-central1", "a")
    monkeypatch.setenv("FBS_ENVS_FILE", str(private))
    assert load_env_config("dev").project == "p"
    with pytest.raises(EnvError, match="not set up yet"):
        load_env_config("prod")


@pytest.mark.parametrize("env, cloud, ok", [
    ("local", False, True), ("local", True, False),
    ("dev", False, True), ("dev", True, True),
    ("prod", False, True), ("prod", True, True),
])
def test_where_each_env_may_run(env, cloud, ok):
    e = Env(name=env, kind="local" if env == "local" else "gcp", buckets={})
    if ok:
        check_allowed(e, cloud)
    else:
        with pytest.raises(EnvError):
            check_allowed(e, cloud)


def test_cloud_request_is_the_local_command_line():
    job = load_jobs()["list-worlds"]
    req = cloud_request(job, DEV, ["--round", D], 1)
    assert req == {"name": "projects/proj/locations/us-central1/jobs/fbs-dev-list-worlds",
                   "overrides": {"containerOverrides": [{"args": ["--env", "dev", "list-worlds", "--round", D]}],
                                 "taskCount": 1}}


def test_cli_dry_run_submit(monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_env_config", lambda name: DEV)
    monkeypatch.setattr(cli.admin, "deployed_image", lambda job, env: None)
    cli.main(["--env", "dev", "--cloud", "--dry-run", "list-worlds", "--round", D])
    out = json.loads(capsys.readouterr().out)
    assert out["overrides"]["containerOverrides"][0]["args"] == ["--env", "dev", "list-worlds", "--round", D]


def test_cli_refuses_cloud_with_local_storage():
    with pytest.raises(SystemExit, match="cannot use local storage"):
        cli.main(["--env", "local", "--cloud", "list-worlds", "--round", D])


def test_cli_local_run(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FBSIM_LIVE_LOCAL_ID_KEY", "ab" * 32)
    (tmp_path / "fbs-private" / "rounds" / D).mkdir(parents=True)
    (tmp_path / "fbs-private" / "rounds" / D / "round.json").write_text(json.dumps(CONFIG))
    cli.main(["--env", "local", "--local-root", str(tmp_path), "list-worlds", "--round", D])
    assert "listed 1 worlds" in capsys.readouterr().out
    assert len((tmp_path / "fbs-private" / "rounds" / D / "world_ids.jsonl").read_text().splitlines()) == 1
    manifest = json.loads((tmp_path / "fbs-private" / "rounds" / D / "manifests" / "list-worlds.json").read_text())
    assert manifest["env"] == "local" and manifest["status"] == "done"


def _fanout_job(calls):
    return Job(name="fan", func=lambda ctx, a: calls.append((ctx.task_index, ctx.task_count)), help="",
               add_args=lambda p: None, tasks=lambda ctx, a: 3)


def test_local_runner_runs_every_task(tmp_path):
    calls = []
    run_here(_fanout_job(calls), load_env_config("local"), None, tmp_path)
    assert calls == [(0, 3), (1, 3), (2, 3)]


def test_cloud_task_runs_only_its_index(tmp_path, monkeypatch):
    for k, v in {"CLOUD_RUN_JOB": "fbs-dev-fan", "CLOUD_RUN_TASK_INDEX": "1", "CLOUD_RUN_TASK_COUNT": "3"}.items():
        monkeypatch.setenv(k, v)
    calls = []
    run_here(_fanout_job(calls), load_env_config("local"), None, tmp_path)
    assert calls == [(1, 3)]


@pytest.fixture
def prod_local(tmp_path, monkeypatch):
    """A prod environment backed by a local folder, holding one round config, with code checks stubbed."""
    prod = Env(name="prod", kind="local", buckets={"private": "fbs-private", "public": "fbs-public"},
               id_key_var="FBSIM_LIVE_LOCAL_ID_KEY")
    monkeypatch.setattr(cli, "load_env_config", lambda name: prod)
    monkeypatch.setattr(context, "check_prod_code", lambda: ("abc123", False))
    monkeypatch.setattr(cli, "check_prod_code", lambda: ("abc123", False))
    monkeypatch.setenv("FBSIM_LIVE_LOCAL_ID_KEY", "ab" * 32)
    (tmp_path / "fbs-private" / "rounds" / D).mkdir(parents=True)
    (tmp_path / "fbs-private" / "rounds" / D / "round.json").write_text(json.dumps(CONFIG))
    return ["--env", "prod", "--local-root", str(tmp_path)], tmp_path / "fbs-private" / "rounds" / D


def _tty(monkeypatch, answer):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: answer)


def test_prod_needs_typed_confirmation(prod_local, monkeypatch):
    flags, rd = prod_local
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(SystemExit, match="--yes-prod"):
        cli.main([*flags, "list-worlds", "--round", D])
    _tty(monkeypatch, "y")
    with pytest.raises(SystemExit, match="not confirmed"):
        cli.main([*flags, "list-worlds", "--round", D])
    assert not (rd / "world_ids.jsonl").exists()
    _tty(monkeypatch, "prod")
    cli.main([*flags, "list-worlds", "--round", D])
    assert json.loads((rd / "manifests" / "list-worlds.json").read_text())["prod_confirmed"] == "prompt"


def test_prod_yes_flag_is_recorded(prod_local, monkeypatch):
    flags, rd = prod_local
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    cli.main([*flags, "--yes-prod", "list-worlds", "--round", D])
    assert json.loads((rd / "manifests" / "list-worlds.json").read_text())["prod_confirmed"] == "--yes-prod"


@pytest.mark.parametrize("status, remote, error", [
    ("", "origin/bench", None), (" M x.py", "origin/bench", "clean checkout"), ("", "", "pushed commit"),
])
def test_prod_code_must_be_clean_and_pushed(monkeypatch, status, remote, error):
    answers = {"rev-parse": "abc123", "status": status, "branch": remote}
    monkeypatch.setattr(context, "_git", lambda *a: answers[a[0]])
    monkeypatch.delenv(context.IMAGE_COMMIT_VAR, raising=False)
    if error is None:
        assert context.check_prod_code() == ("abc123", False)
    else:
        with pytest.raises(EnvError, match=error):
            context.check_prod_code()


def test_cli_local_run_with_config_upload(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FBSIM_LIVE_LOCAL_ID_KEY", "ab" * 32)
    cfg = tmp_path / "my-round.json"
    cfg.write_text(json.dumps(CONFIG))
    cli.main(["--env", "local", "--local-root", str(tmp_path / "root"), "list-worlds", "--config", str(cfg)])
    out = capsys.readouterr().out
    assert f"uploaded rounds/{D}/round.json" in out and "listed 1 worlds" in out
    assert (tmp_path / "root" / "fbs-private" / "rounds" / D / "round.json").read_bytes() == cfg.read_bytes()


def test_cli_round_and_config_are_exclusive(capsys):
    for extra in ([], ["--round", D, "--config", "x.json"]):
        with pytest.raises(SystemExit):
            cli.main(["--env", "local", "list-worlds", *extra])
    assert "--round" in capsys.readouterr().err


def test_cli_refuses_local_file_with_cloud(monkeypatch):
    monkeypatch.setattr(cli, "load_env_config", lambda name: DEV)
    with pytest.raises(SystemExit, match="--config names a local file"):
        cli.main(["--env", "dev", "--cloud", "--dry-run", "list-worlds", "--config", "x.json"])


@pytest.mark.parametrize("flag", ["--dry-run", "--wait"])
def test_cli_refuses_cloud_only_flags_on_local_runs(tmp_path, flag):
    with pytest.raises(SystemExit, match=f"{flag} only works with --cloud"):
        cli.main(["--env", "local", "--local-root", str(tmp_path), flag, "list-worlds", "--round", D])
    assert not any(tmp_path.iterdir())


def test_code_version_without_git_is_a_clean_error(monkeypatch):
    def no_git(*args):
        raise FileNotFoundError("git")
    monkeypatch.setattr(context, "_git", no_git)
    monkeypatch.delenv(context.IMAGE_COMMIT_VAR, raising=False)
    with pytest.raises(EnvError, match="cannot tell the code version"):
        context.code_version()


def test_local_runner_keeps_going_after_a_failed_task(tmp_path, capsys):
    calls = []

    def func(ctx, a):
        calls.append(ctx.task_index)
        if ctx.task_index == 1:
            raise RuntimeError("boom")

    job = Job(name="fan", func=func, help="", add_args=lambda p: None, tasks=lambda ctx, a: 3)
    with pytest.raises(EnvError, match="1 of 3 tasks failed"):
        run_here(job, load_env_config("local"), None, tmp_path)
    assert calls == [0, 1, 2] and "task 1/3 failed: boom" in capsys.readouterr().err


def test_status_lists_the_round_and_failures(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("FBSIM_LIVE_LOCAL_ID_KEY", "ab" * 32)
    private = tmp_path / "fbs-private"
    (private / "rounds" / D).mkdir(parents=True)
    (private / "rounds" / D / "round.json").write_text(json.dumps(CONFIG))
    cli.main(["--env", "local", "--local-root", str(tmp_path), "list-worlds", "--round", D])
    capsys.readouterr()
    cli.main(["--env", "local", "--local-root", str(tmp_path), "status", "--round", D])
    assert "1 worlds: 1 not generated" in capsys.readouterr().out
    wid = json.loads((private / "rounds" / D / "world_ids.jsonl").read_text())
    (private / "bank" / wid / "manifest.json").write_text(json.dumps({"status": "failed", "failure": "boom"}))
    cli.main(["--env", "local", "--local-root", str(tmp_path), "status", "--round", D, "--problems"])
    assert f"{wid}  micropolis primary failed: boom" in capsys.readouterr().out
