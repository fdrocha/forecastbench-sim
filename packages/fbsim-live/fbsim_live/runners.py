"""Run a job here, or submit it to Cloud Run as {env, job, args}."""

import argparse
import json
import os
import sys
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
    if count == 1:
        job.func(make_context(job.name, env, local_root, 0, 1, prod_confirmed=prod_confirmed), args)
        return
    failed = []
    for index in range(count):  # as on Cloud Run, a failed task does not stop the others
        try:
            job.func(make_context(job.name, env, local_root, index, count, prod_confirmed=prod_confirmed), args)
        except Exception as e:  # noqa: BLE001
            print(f"task {index}/{count} failed: {e}", file=sys.stderr)
            failed.append(index)
    if failed:
        raise EnvError(f"{job.name}: {len(failed)} of {count} tasks failed")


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
        from google.api_core.exceptions import GoogleAPICallError

        try:
            execution, error = op.result(), None
            print(f"{execution.name}: {execution.succeeded_count} succeeded, {execution.failed_count} failed")
            if execution.failed_count:
                error = f"{execution.failed_count} tasks failed"
        except GoogleAPICallError as e:  # the execution itself failed
            error = f"the execution failed: {e.message}"
        if job.bank_job and getattr(args, "round", None):
            from fbsim_live.status import print_round_status

            print_round_status(make_context(job.name, env, local_root), args.round, problems_only=True)
        if error:
            raise EnvError(f"{job.name}: {error}")
    return request

