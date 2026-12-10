"""Run a job here, or submit it to Cloud Run as {env, job, args}."""

import argparse
import json
import os
from pathlib import Path

from fbsim_live.context import make_context
from fbsim_live.envs import Env, EnvError, in_cloud_run
from fbsim_live.registry import Job


def task_count(job: Job, env: Env, args: argparse.Namespace, local_root: str | Path) -> int:
    if job.tasks is None:
        return 1
    n = job.tasks(make_context(job.name, env, local_root), args)
    if n < 1:
        raise EnvError(f"{job.name}: no tasks to run")
    return n


def run_here(job: Job, env: Env, args: argparse.Namespace, local_root: str | Path,
             prod_confirmed: str | None = None) -> None:
    """In a Cloud Run task, run that task; elsewhere, run every task in turn."""
    if in_cloud_run():
        index, count = int(os.environ["CLOUD_RUN_TASK_INDEX"]), int(os.environ["CLOUD_RUN_TASK_COUNT"])
        job.func(make_context(job.name, env, local_root, index, count), args)
        return
    count = task_count(job, env, args, local_root)
    for index in range(count):
        job.func(make_context(job.name, env, local_root, index, count, prod_confirmed=prod_confirmed), args)


def cloud_request(job: Job, env: Env, job_argv: list[str], tasks: int) -> dict:
    """The Cloud Run execution: the local command line minus --cloud, with its task count."""
    return {
        "name": f"projects/{env.project}/locations/{env.region}/jobs/{job.cloud_job_name(env.name)}",
        "overrides": {"containerOverrides": [{"args": ["--env", env.name, job.name, *job_argv]}], "taskCount": tasks},
    }


def submit(job: Job, env: Env, args: argparse.Namespace, job_argv: list[str], local_root: str | Path,
           wait: bool, dry_run: bool) -> dict:
    request = cloud_request(job, env, job_argv, task_count(job, env, args, local_root))
    if dry_run:
        print(json.dumps(request, indent=2))
        return request
    from google.cloud import run_v2

    o = request["overrides"]
    op = run_v2.JobsClient().run_job(request=run_v2.RunJobRequest(
        name=request["name"],
        overrides=run_v2.RunJobRequest.Overrides(
            container_overrides=[run_v2.RunJobRequest.Overrides.ContainerOverride(args=o["containerOverrides"][0]["args"])],
            task_count=o["taskCount"])))
    print(f"submitted {request['name']} ({o['taskCount']} tasks): {op.metadata.name}")
    if wait:
        execution = op.result()
        print(f"{execution.name}: {execution.succeeded_count} succeeded, {execution.failed_count} failed")
        if execution.failed_count:
            raise EnvError(f"{job.name}: {execution.failed_count} tasks failed")
    return request

