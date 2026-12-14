"""deploy (with prod image tags), cleanup-images and clear-buckets, with gcloud replaced by a recorder."""

import json
import subprocess

import pytest
from fbsim_live import admin, cli
from fbsim_live.envs import Env, EnvError, load_env_config
from fbsim_live.registry import load_jobs

DEV = Env(name="dev", kind="gcp", buckets={"private": "p", "public": "q"}, project="proj", region="us-central1",
          id_key_secret="s", service_account="sa", image_repo="reg/proj/fbs")
PROD = Env(name="prod", kind="gcp", buckets={"private": "pp", "public": "pq"}, project="proj", region="us-central1",
           id_key_secret="s2", service_account="sa2", image_repo="reg/proj/fbs")


class FakeGcloud:
    """Records gcloud calls; `existing` image refs describe successfully, `images` is the repository listing."""

    def __init__(self, existing=(), images=()):
        self.calls, self.existing, self.images = [], set(existing), list(images)

    def __call__(self, *args, check=True):
        self.calls.append(list(args))
        if args[:4] == ("artifacts", "docker", "images", "describe"):
            ok = args[4] in self.existing
            return subprocess.CompletedProcess(args, 0 if ok else 1, "", "" if ok else "NOT_FOUND: no such image")
        if args[:4] == ("artifacts", "docker", "images", "list"):
            return subprocess.CompletedProcess(args, 0, json.dumps(self.images), "")
        return subprocess.CompletedProcess(args, 0, "", "")

    def named(self, *prefix):
        return [c for c in self.calls if tuple(c[:len(prefix)]) == prefix]


@pytest.fixture
def gc(monkeypatch):
    fake = FakeGcloud()
    monkeypatch.setattr(admin, "gcloud", fake)
    monkeypatch.setattr(admin, "code_version", lambda: ("abc123", False))
    monkeypatch.setattr(admin.subprocess, "run", lambda cmd, **k: subprocess.CompletedProcess(cmd, 0))
    return fake


def test_deploy_builds_missing_image_then_deploys(gc, capsys):
    admin.deploy(load_jobs(), DEV, ["list-worlds"], dry_run=False)
    out = capsys.readouterr().out
    assert "reg/proj/fbs/fbs-base:abc123: building" in out
    assert len(gc.named("builds", "submit")) == 1
    (dep,) = gc.named("run", "jobs", "deploy")
    assert dep[3] == "fbs-dev-list-worlds" and "--image=reg/proj/fbs/fbs-base:abc123" in dep
    env_file = next(a for a in dep if a.startswith("--env-vars-file=")).split("=", 1)[1]
    assert "--env-vars-file" in " ".join(dep) and env_file.endswith("env-vars.json")


def test_deploy_skips_existing_image(gc, capsys):
    gc.existing.add("reg/proj/fbs/fbs-base:abc123")
    admin.deploy(load_jobs(), DEV, ["list-worlds"], dry_run=False)
    assert "already built" in capsys.readouterr().out
    assert not gc.named("builds") and len(gc.named("run", "jobs", "deploy")) == 1


def test_deploy_dry_run_changes_nothing(gc, capsys):
    admin.deploy(load_jobs(), DEV, ["list-worlds"], dry_run=True)
    out = capsys.readouterr().out
    assert "would build" in out and "would run: gcloud run jobs deploy fbs-dev-list-worlds" in out
    assert [c[:4] for c in gc.calls] == [["artifacts", "docker", "images", "describe"]]


def test_deploy_build_config(tmp_path):
    cmds, config = admin.build_commands(DEV, "base", "abc123", tmp_path)
    assert cmds[0][-6:] == ["abc123", "--", "pyproject.toml", "uv.lock", "packages/fbsim-core", "packages/fbsim-live"]
    args = config["steps"][0]["args"]
    assert args[args.index("-f") + 1] == "packages/fbsim-live/docker/base.Dockerfile"
    assert "FBS_COMMIT=abc123" in args and config["images"] == ["reg/proj/fbs/fbs-base:abc123"]


def test_deploy_refusals(gc, monkeypatch):
    with pytest.raises(EnvError, match="cloud environment"):
        admin.deploy(load_jobs(), load_env_config("local"), [], dry_run=True)
    with pytest.raises(EnvError, match="unknown job"):
        admin.deploy(load_jobs(), DEV, ["nope"], dry_run=True)
    monkeypatch.setattr(admin, "code_version", lambda: ("abc123", True))
    with pytest.raises(EnvError, match="clean checkout"):
        admin.deploy(load_jobs(), DEV, ["list-worlds"], dry_run=True)


def test_deployed_jobs_read_their_env_from_the_job(monkeypatch, tmp_path):
    monkeypatch.setenv("FBS_ENVS_JSON", json.dumps({"dev": admin.env_section(DEV)}))
    assert load_env_config("dev", private=tmp_path / "none.toml") == DEV


def test_prod_deploy_tags_the_image_before_deploying(gc, monkeypatch):
    monkeypatch.setattr(admin, "check_prod_code", lambda: ("abc123", False))
    gc.existing.add("reg/proj/fbs/fbs-base:abc123")
    admin.deploy(load_jobs(), PROD, [], dry_run=False)
    tag = ["artifacts", "docker", "tags", "add", "reg/proj/fbs/fbs-base:abc123", "reg/proj/fbs/fbs-base:prod-abc123"]
    assert tag in gc.calls and gc.calls.index(tag) < gc.calls.index(gc.named("run", "jobs", "deploy")[0])


def test_dev_deploy_does_not_tag(gc):
    admin.deploy(load_jobs(), DEV, ["list-worlds"], dry_run=False)
    assert not gc.named("artifacts", "docker", "tags")


IMAGES = [
    {"package": "reg/proj/fbs/fbs-base", "version": "sha256:" + "a" * 64, "tags": ["abc123", "prod-abc123"]},
    {"package": "reg/proj/fbs/fbs-base", "version": "sha256:" + "b" * 64, "tags": "def456"},
    {"package": "reg/proj/fbs/fbs-base", "version": "sha256:" + "c" * 64, "tags": []},
    {"package": "reg/proj/fbs/other", "version": "sha256:" + "d" * 64, "tags": []},
]


def test_cleanup_keeps_prod_tagged_images(gc):
    gc.images = IMAGES
    admin.cleanup_images(DEV, dry_run=False, yes=True)
    deleted = [c[4] for c in gc.named("artifacts", "docker", "images", "delete")]
    assert deleted == ["reg/proj/fbs/fbs-base@sha256:" + "b" * 64, "reg/proj/fbs/fbs-base@sha256:" + "c" * 64]


def test_cleanup_dry_run_and_confirmation(gc, monkeypatch):
    gc.images = IMAGES
    admin.cleanup_images(DEV, dry_run=True, yes=False)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "y")
    with pytest.raises(EnvError, match="not confirmed"):
        admin.cleanup_images(DEV, dry_run=False, yes=False)
    assert not gc.named("artifacts", "docker", "images", "delete")


def test_clear_buckets_local(tmp_path, monkeypatch, capsys):
    (tmp_path / "fbs-private" / "rounds").mkdir(parents=True)
    (tmp_path / "fbs-private" / "rounds" / "x.json").write_text("{}")
    local = load_env_config("local")
    admin.clear_buckets(local, tmp_path, dry_run=True, yes=False)
    assert "1 objects" in capsys.readouterr().out and (tmp_path / "fbs-private").exists()
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: "local")
    admin.clear_buckets(local, tmp_path, dry_run=False, yes=False)
    assert not (tmp_path / "fbs-private").exists()


def test_clear_buckets_never_on_prod():
    with pytest.raises(EnvError, match="never on 'prod'"):
        admin.clear_buckets(PROD, ".", dry_run=True, yes=True)


def test_cli_admin_commands_refuse_cloud(monkeypatch):
    monkeypatch.setattr(cli, "load_env_config", lambda name: DEV)
    with pytest.raises(SystemExit, match="runs here"):
        cli.main(["--env", "dev", "--cloud", "deploy"])


@pytest.fixture
def deployed(monkeypatch):
    """The deployed image (settable) and a clean checkout at abc123."""
    state = {"image": "reg/proj/fbs/fbs-base:abc123"}
    monkeypatch.setattr(admin, "deployed_image", lambda job, env: state["image"])
    monkeypatch.setattr(admin, "code_version", lambda: ("abc123", False))
    return state


def _answer(monkeypatch, answer):
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt: pytest.fail("asked") if answer is None else answer)


def test_cloud_run_names_the_deployed_image(deployed, monkeypatch, capsys):
    _answer(monkeypatch, None)
    job = load_jobs()["list-worlds"]
    assert admin.check_deployed_code(job, DEV, dry_run=False) == "reg/proj/fbs/fbs-base:abc123"
    assert admin.check_deployed_code(job, PROD, dry_run=False) == "reg/proj/fbs/fbs-base:abc123"
    assert "fbs-dev-list-worlds runs reg/proj/fbs/fbs-base:abc123" in capsys.readouterr().err


@pytest.mark.parametrize("image, dirty", [("reg/proj/fbs/fbs-base:old999", False),
                                          ("reg/proj/fbs/fbs-base:abc123", True)])
def test_dev_asks_when_deployed_code_differs(deployed, monkeypatch, capsys, image, dirty):
    deployed["image"] = image
    monkeypatch.setattr(admin, "code_version", lambda: ("abc123", dirty))
    job = load_jobs()["list-worlds"]
    _answer(monkeypatch, "n")
    with pytest.raises(EnvError, match="not run"):
        admin.check_deployed_code(job, DEV, dry_run=False)
    assert "warning:" in capsys.readouterr().err
    _answer(monkeypatch, "y")
    assert admin.check_deployed_code(job, DEV, dry_run=False) == image
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(EnvError, match="run from a terminal"):
        admin.check_deployed_code(job, DEV, dry_run=False)


def test_prod_refuses_when_deployed_code_differs(deployed, monkeypatch):
    deployed["image"] = "reg/proj/fbs/fbs-base:old999"
    _answer(monkeypatch, None)
    with pytest.raises(EnvError, match="runs commit old999"):
        admin.check_deployed_code(load_jobs()["list-worlds"], PROD, dry_run=False)
    admin.check_deployed_code(load_jobs()["list-worlds"], PROD, dry_run=True)  # dry run: warning only


def test_cloud_run_of_undeployed_job(deployed, capsys):
    deployed["image"] = None
    with pytest.raises(EnvError, match="not deployed"):
        admin.check_deployed_code(load_jobs()["list-worlds"], DEV, dry_run=False)
    assert admin.check_deployed_code(load_jobs()["list-worlds"], DEV, dry_run=True) == "(not deployed)"


def test_gen_micropolis_is_retried_once_and_the_alert_matches_its_failure_line():
    from pathlib import Path

    from fbsim_live.context import FAILURE_MARKER

    jobs = load_jobs()
    cmd = admin.deploy_command(jobs["gen-micropolis"], DEV, "abc", Path("e.json"))
    assert "--max-retries=1" in cmd
    assert "--max-retries=0" in admin.deploy_command(jobs["list-worlds"], DEV, "abc", Path("e.json"))
    f = admin.alert_filter(DEV)
    assert 'job_name=~"^fbs-dev-"' in f and f'textPayload:"{FAILURE_MARKER}"' in f
    assert admin.alert_policy(DEV, "ch")["notificationChannels"] == ["ch"]


def test_setup_alerts_needs_an_address(monkeypatch):
    import pytest
    from fbsim_live import admin
    from fbsim_live.envs import Env, EnvError

    monkeypatch.setattr(admin, "_gcp", lambda env, what: None)
    env = Env(name="dev", kind="gcp", buckets={"private": "p", "public": "q"}, project="proj")
    with pytest.raises(EnvError, match="alert_email"):
        admin.setup_alerts(env, None, dry_run=True)
