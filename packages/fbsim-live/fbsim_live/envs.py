"""Storage environments (local, dev, prod) from envs.toml, and the rules on where each may be used."""

import json
import os
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from fbsim_core.local import CREDENTIALS_DIR, data_dir

ENVS_FILE = Path(__file__).with_name("envs.toml")
PRIVATE_ENVS_VAR = "FBS_ENVS_FILE"  # optional; default below
PRIVATE_ENVS_FILE = CREDENTIALS_DIR / "fbsim-live" / "envs.toml"
ENVS_JSON_VAR = "FBS_ENVS_JSON"  # {env: section}, set on each Cloud Run job by deploy; images hold no real names
BUCKETS = ("private", "public")
DEFAULT_LOCAL_ROOT = data_dir("fbsim-live")


class EnvError(RuntimeError):
    """An environment is unknown, not set up, or not allowed here."""


@dataclass(frozen=True)
class Env:
    name: str
    kind: str  # "local" or "gcp"
    buckets: dict[str, str]
    id_key_var: str | None = None
    project: str | None = None
    region: str | None = None
    id_key_secret: str | None = None
    service_account: str | None = None
    image_repo: str | None = None
    extra: dict = field(default_factory=dict)

    @property
    def is_local(self) -> bool:
        return self.kind == "local"


def in_cloud_run() -> bool:
    return "CLOUD_RUN_JOB" in os.environ


def private_envs_file() -> Path:
    return Path(os.environ.get(PRIVATE_ENVS_VAR) or PRIVATE_ENVS_FILE)


def load_env_config(name: str, path: Path = ENVS_FILE, private: Path | None = None) -> Env:
    """Environment `name` from envs.toml, overridden key by key by the private file (real names, not in git)."""
    private = private_envs_file() if private is None else private
    with open(path, "rb") as f:
        all_envs = tomllib.load(f)
    overrides = []
    if private.is_file():
        with open(private, "rb") as f:
            overrides.append(tomllib.load(f))
    if os.environ.get(ENVS_JSON_VAR):
        overrides.append(json.loads(os.environ[ENVS_JSON_VAR]))
    for override in overrides:
        for env_name, values in override.items():
            all_envs[env_name] = {**all_envs.get(env_name, {}), **values}
    if name not in all_envs:
        raise EnvError(f"unknown environment {name!r} (known: {', '.join(all_envs)})")
    raw = dict(all_envs[name])
    todo = sorted(k for k, v in raw.items() if isinstance(v, str) and "TODO" in v)
    todo += sorted(f"buckets.{k}" for k, v in raw.get("buckets", {}).items() if "TODO" in v)
    if todo:
        raise EnvError(f"environment {name!r} is not set up yet: fill in {', '.join(todo)} in {private}"
                       f" (see {path})")
    if raw.get("kind") not in ("local", "gcp"):
        raise EnvError(f"environment {name!r}: kind must be local or gcp")
    if sorted(raw.get("buckets", {})) != sorted(BUCKETS):
        raise EnvError(f"environment {name!r}: buckets must name exactly {BUCKETS}")
    known = set(Env.__dataclass_fields__) - {"name", "extra"}
    return Env(name=name, **{k: v for k, v in raw.items() if k in known},
               extra={k: v for k, v in raw.items() if k not in known})


def env_section(env: Env) -> dict:
    """The envs.toml section that loads back as `env`."""
    raw = {k: v for k, v in asdict(env).items() if k not in ("name", "extra") and v is not None}
    return {**raw, **env.extra}


def check_allowed(env: Env, cloud: bool) -> None:
    """Cloud Run cannot use local storage."""
    if cloud and env.is_local:
        raise EnvError("a Cloud Run job cannot use local storage; use --env dev or --env prod")
