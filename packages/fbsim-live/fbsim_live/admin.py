"""Commands that manage the cloud setup rather than run a job: deploy, cleanup-images, clear-buckets."""

import json
import shlex
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from fbsim_core.local import REPO_ROOT

from fbsim_live.context import FAILURE_MARKER, check_prod_code, code_version
from fbsim_live.envs import ENVS_JSON_VAR, Env, EnvError, env_section
from fbsim_live.registry import Job

PROD_TAG_PREFIX = "prod-"
CLEARABLE_ENVS = ("local", "dev")


@dataclass(frozen=True)
class Image:
    dockerfile: str  # relative to the repo root, which is the build context
    paths: tuple[str, ...]  # what the build context holds: `git archive HEAD -- <paths>`
    check: tuple[str, ...] = ()  # run inside the built image before it is pushed; a failure stops the build


IMAGES = {
    "base": Image("packages/fbsim-live/docker/base.Dockerfile",
                  ("pyproject.toml", "uv.lock", "packages/fbsim-core", "packages/fbsim-live")),
    "micropolis": Image("packages/fbsim-live/docker/micropolis.Dockerfile",
                        ("pyproject.toml", "uv.lock", "packages/fbsim-core", "packages/fbsim-benchmark",
                         "packages/fbsim-live", "worlds/micropolis"),
                        check=("/app/.venv/bin/python", "-m", "fbsim_live.golden", "micropolis")),
}


def gcloud(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """Run gcloud; tests replace this."""
    try:
        return subprocess.run(["gcloud", *args], check=check, capture_output=True, text=True)
    except FileNotFoundError:
        raise EnvError("gcloud is not installed or not on PATH") from None
    except subprocess.CalledProcessError as e:
        raise EnvError(f"gcloud {shlex.join(args[:4])} ... failed:\n{e.stderr.strip()}") from None


def confirm(question: str, answer: str, yes: bool) -> None:
    """Have a person type `answer`; `yes` skips this (scripts)."""
    if yes:
        return
    if not sys.stdin.isatty():
        raise EnvError("this needs a typed confirmation: run from a terminal, or pass --yes")
    if input(f'{question} Type "{answer}" to continue: ').strip() != answer:
        raise EnvError("not confirmed; nothing was changed")


def _gcp(env: Env, what: str) -> None:
    if env.is_local:
        raise EnvError(f"{what} needs a cloud environment (dev or prod), not {env.name!r}")


# ---------- deploy ----------

def image_ref(env: Env, image: str, tag: str) -> str:
    return f"{env.image_repo}/fbs-{image}:{tag}"


def image_exists(ref: str) -> bool:
    r = gcloud("artifacts", "docker", "images", "describe", ref, "--format=value(image_summary.digest)", check=False)
    if r.returncode == 0:
        return True
    if "NOT_FOUND" in r.stderr or "not found" in r.stderr.lower():
        return False
    raise EnvError(f"cannot tell whether {ref} exists:\n{r.stderr.strip()}")


def build_commands(env: Env, image: str, commit: str, workdir: Path) -> tuple[list[list[str]], dict]:
    """git archive of the commit, then one Cloud Build build pushing fbs-<image>:<commit>."""
    spec, ref = IMAGES[image], image_ref(env, image, commit)
    source, config = workdir / f"{image}.tar.gz", workdir / f"{image}.cloudbuild.json"
    build = {
        "steps": [{"name": "gcr.io/cloud-builders/docker",
                   "args": ["build", "-f", spec.dockerfile, "--build-arg", f"FBS_COMMIT={commit}",
                            "--build-arg", f"FBS_IMAGE={ref}", "-t", ref, "."]}]
        + ([{"name": ref, "entrypoint": spec.check[0], "args": list(spec.check[1:])}] if spec.check else []),
        "images": [ref],
    }
    return [
        ["git", "-C", str(REPO_ROOT), "archive", "--format=tar.gz", "-o", str(source), commit, "--", *spec.paths],
        ["gcloud", "builds", "submit", str(source), f"--config={config}", f"--project={env.project}",
         f"--region={env.region}"],
    ], build


def deploy_command(job: Job, env: Env, commit: str, env_vars_file: Path) -> list[str]:
    return ["gcloud", "run", "jobs", "deploy", job.cloud_job_name(env.name),
            f"--project={env.project}", f"--region={env.region}",
            f"--image={image_ref(env, job.image, commit)}", f"--service-account={env.service_account}",
            f"--cpu={job.cpu}", f"--memory={job.memory}", f"--task-timeout={job.timeout}", f"--max-retries={job.max_retries}",
            f"--env-vars-file={env_vars_file}", f"--labels=fbs-env={env.name},fbs-job={job.name}"]


def deploy(jobs: dict[str, Job], env: Env, names: list[str], dry_run: bool) -> None:
    """Build each image the jobs need unless fbs-<image>:<commit> exists, then deploy the jobs on it."""
    _gcp(env, "deploy")
    commit, dirty = check_prod_code() if env.name == "prod" else code_version()
    if dirty:
        raise EnvError("deploy needs a clean checkout: images are tagged with the commit")
    if unknown := [n for n in names if n not in jobs]:
        raise EnvError(f"unknown job(s): {', '.join(unknown)}")
    selected = [jobs[n] for n in names] if names else list(jobs.values())
    if missing := sorted({j.image for j in selected} - set(IMAGES)):
        raise EnvError(f"no Dockerfile registered for image(s): {', '.join(missing)}")
    with tempfile.TemporaryDirectory(prefix="fbs-deploy-") as tmp:
        workdir = Path(tmp)
        for image in sorted({j.image for j in selected}):
            ref = image_ref(env, image, commit)
            if image_exists(ref):
                print(f"{ref}: already built")
                continue
            cmds, config = build_commands(env, image, commit, workdir)
            (workdir / f"{image}.cloudbuild.json").write_text(json.dumps(config, indent=2))
            print(f"{ref}: {'would build' if dry_run else 'building'} with Cloud Build")
            _run(cmds, dry_run)
        if env.name == "prod":  # before deploying: whatever prod can run is tagged, so cleanup-images keeps it
            _run([prod_tag_command(env, image, commit) for image in sorted({j.image for j in selected})], dry_run)
        env_vars = workdir / "env-vars.json"  # YAML accepts JSON
        env_vars.write_text(json.dumps({ENVS_JSON_VAR: json.dumps({env.name: env_section(env)})}))
        _run([deploy_command(j, env, commit, env_vars) for j in selected], dry_run)


def _run(cmds: list[list[str]], dry_run: bool) -> None:
    for cmd in cmds:
        print(("would run: " if dry_run else "+ ") + shlex.join(cmd), flush=True)
        if not dry_run:
            if cmd[0] == "gcloud":
                gcloud(*cmd[1:])
            elif subprocess.run(cmd, check=False).returncode:
                raise EnvError(f"failed: {shlex.join(cmd)}")


# ---------- prod tags ----------

def prod_tag_command(env: Env, image: str, commit: str) -> list[str]:
    """Tag fbs-<image>:<commit> as prod-<commit>: deployed to prod, so cleanup-images keeps it."""
    return ["gcloud", "artifacts", "docker", "tags", "add", image_ref(env, image, commit),
            image_ref(env, image, PROD_TAG_PREFIX + commit)]


# ---------- the deployed code, before a cloud run ----------

def deployed_image(job: Job, env: Env) -> str | None:
    """The image the Cloud Run job fbs-<env>-<job> runs; None if it is not deployed."""
    from google.api_core.exceptions import NotFound
    from google.cloud import run_v2

    name = f"projects/{env.project}/locations/{env.region}/jobs/{job.cloud_job_name(env.name)}"
    try:
        return run_v2.JobsClient().get_job(name=name).template.template.containers[0].image
    except NotFound:
        return None


def _same_commit(a: str, b: str) -> bool:
    return a.startswith(b) or b.startswith(a)  # abbreviations may differ in length


def check_deployed_code(job: Job, env: Env, dry_run: bool) -> str:
    """Name the image a cloud run will use; if it is not the checkout's code, refuse in prod and ask in dev."""
    cloud_job = job.cloud_job_name(env.name)
    image = deployed_image(job, env)
    if image is None:
        problem = f"{cloud_job} is not deployed: run `fbs --env {env.name} deploy {job.name}`"
        if dry_run:
            print(f"warning: {problem}", file=sys.stderr)
            return "(not deployed)"
        raise EnvError(problem)
    print(f"{cloud_job} runs {image}", file=sys.stderr)
    deployed = image.rpartition(":")[2] if "@" not in image else image
    local, dirty = code_version()
    if _same_commit(deployed, local) and not dirty:
        return image
    problem = (f"{cloud_job} runs commit {deployed}, but your checkout is at {local}"
               + (" with uncommitted changes" if dirty else "")
               + f"; to run your code, commit it and run `fbs --env {env.name} deploy {job.name}`")
    if dry_run:
        print(f"warning: {problem}", file=sys.stderr)
    elif env.name == "prod":
        raise EnvError(problem)
    else:
        print(f"warning: {problem}", file=sys.stderr)
        if not sys.stdin.isatty():
            raise EnvError("not run: the deployed code differs from the checkout (run from a terminal to confirm)")
        if input("Run the deployed code anyway? [y/N] ").strip().lower() not in ("y", "yes"):
            raise EnvError("not run")
    return image


# ---------- cleanup-images ----------

def _tags(entry: dict) -> list[str]:
    tags = entry.get("tags") or []
    return [t.strip() for t in tags.split(",")] if isinstance(tags, str) else list(tags)


def list_images(env: Env) -> list[dict]:
    out = gcloud("artifacts", "docker", "images", "list", env.image_repo, "--include-tags", "--format=json").stdout
    return [e for e in json.loads(out or "[]") if e["package"].rsplit("/", 1)[-1].startswith("fbs-")]


def cleanup_images(env: Env, dry_run: bool, yes: bool) -> None:
    """Delete every fbs-* image version that has no prod-* tag."""
    _gcp(env, "cleanup-images")
    entries = list_images(env)
    keep = [e for e in entries if any(t.startswith(PROD_TAG_PREFIX) for t in _tags(e))]
    drop = [e for e in entries if e not in keep]
    for e in keep:
        print(f"keep    {e['package'].rsplit('/', 1)[-1]}  {', '.join(_tags(e))}")
    for e in drop:
        print(f"delete  {e['package'].rsplit('/', 1)[-1]}  {', '.join(_tags(e)) or '(untagged)'}  {e['version'][:19]}")
    if not drop:
        print(f"nothing to delete in {env.image_repo}")
        return
    if dry_run:
        return
    confirm(f"Delete {len(drop)} image version(s) from {env.image_repo}? Dev jobs deployed on them stop "
            "working until redeployed.", "delete", yes)
    for e in drop:
        gcloud("artifacts", "docker", "images", "delete", f"{e['package']}@{e['version']}", "--delete-tags", "--quiet")
    print(f"deleted {len(drop)} image version(s); kept {len(keep)}")


# ---------- clear-buckets ----------

def clear_buckets(env: Env, local_root: str | Path, dry_run: bool, yes: bool) -> None:
    """Delete every object in the environment's buckets; refused for any environment but local and dev."""
    if env.name not in CLEARABLE_ENVS:
        raise EnvError(f"clear-buckets works only on {' and '.join(CLEARABLE_ENVS)}, never on {env.name!r}")
    if env.is_local:
        roots = [Path(local_root) / b for b in env.buckets.values()]
        counts = {str(r): sum(1 for p in r.rglob("*") if p.is_file()) if r.is_dir() else 0 for r in roots}
    else:
        from google.cloud import storage

        client = storage.Client(project=env.project)
        blobs = {f"gs://{b}": list(client.list_blobs(b)) for b in env.buckets.values()}
        counts = {k: len(v) for k, v in blobs.items()}
    for where, n in counts.items():
        print(f"{where}: {n} objects")
    if dry_run or not sum(counts.values()):
        return
    confirm(f"Delete all {sum(counts.values())} objects of environment {env.name!r}?", env.name, yes)
    if env.is_local:
        for r in roots:
            shutil.rmtree(r, ignore_errors=True)
    else:
        for bucket_blobs in blobs.values():
            for i in range(0, len(bucket_blobs), 100):
                with client.batch():
                    for blob in bucket_blobs[i:i + 100]:
                        blob.delete()
    print(f"cleared {env.name}" + ("" if env.is_local else " (soft-deleted objects stay restorable for 7 days)"))


# ---------- setup-alerts ----------

MONITORING = "https://monitoring.googleapis.com/v3"


def alert_filter(env: Env) -> str:
    """Log entries of the environment's jobs that mean a failure: our own failure line, or a task that died."""
    system = f"projects/{env.project}/logs/run.googleapis.com%2Fvarlog%2Fsystem"
    return (f'resource.type="cloud_run_job" AND resource.labels.job_name=~"^fbs-{env.name}-" AND '
            f'(textPayload:"{FAILURE_MARKER}" OR (logName="{system}" AND (severity>=WARNING OR '
            f'(textPayload:"Container called exit(" AND NOT textPayload:"exit(0)"))))')


def alert_policy(env: Env, channel: str) -> dict:
    return {
        "displayName": f"fbs-{env.name} job failures",
        "combiner": "OR",
        "conditions": [{"displayName": f"a fbs-{env.name} job logged a failure",
                        "conditionMatchedLog": {"filter": alert_filter(env)}}],
        "alertStrategy": {"notificationRateLimit": {"period": "300s"}, "autoClose": "1800s"},
        "notificationChannels": [channel],
        "severity": "ERROR",
        "documentation": {"mimeType": "text/markdown", "content": (
            f"A Cloud Run job of environment `{env.name}` failed. The log line names the job and the world. "
            f"List a round's worlds with `fbs --env {env.name} status --round D --problems`; failed worlds are "
            "redone by running the job again.")},
    }


def _api(method: str, url: str, body: dict | None = None) -> dict:
    import urllib.request

    token = gcloud("auth", "print-access-token").stdout.strip()
    req = urllib.request.Request(url, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        raise EnvError(f"{method} {url}: {e.code} {e.read().decode(errors='replace')[:500]}") from None


def setup_alerts(env: Env, email: str | None, dry_run: bool) -> None:
    """Create (or update) an email channel and the alert policy that emails it on every logged job failure."""
    _gcp(env, "setup-alerts")
    if not email:
        raise EnvError(f"no alert address: set alert_email in the [{env.name}] section of envs.toml or pass --email")
    base = f"{MONITORING}/projects/{env.project}"
    channel_body = {"type": "email", "displayName": f"fbs-{env.name} alerts: {email}", "labels": {"email_address": email}}
    if dry_run:
        print(f"would create the email channel {email} (unless it exists) and the policy:")
        print(json.dumps(alert_policy(env, "<channel>"), indent=2))
        return
    channels = _api("GET", f"{base}/notificationChannels").get("notificationChannels", [])
    channel = next((c["name"] for c in channels
                    if c.get("type") == "email" and c.get("labels", {}).get("email_address") == email), None)
    if channel is None:
        channel = _api("POST", f"{base}/notificationChannels", channel_body)["name"]
        print(f"created email channel {channel}")
    else:
        print(f"email channel exists: {channel}")
    policy = alert_policy(env, channel)
    policies = _api("GET", f"{base}/alertPolicies").get("alertPolicies", [])
    old = next((p for p in policies if p.get("displayName") == policy["displayName"]), None)
    if old is None:
        print(f"created alert policy {_api('POST', f'{base}/alertPolicies', policy)['name']}")
    else:
        _api("PATCH", f"{MONITORING}/{old['name']}", policy)
        print(f"updated alert policy {old['name']}")
