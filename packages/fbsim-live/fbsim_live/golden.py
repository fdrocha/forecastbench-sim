"""Golden runs: a fixed small world per simulator, through the real engine, against stored hashes.

Run by the tests on a checkout and by `deploy` inside each freshly built image, so a change in the engine, its
runtime or the platform that changes any output fails loudly:

    python -m fbsim_live.golden micropolis
"""

import gzip
import hashlib
import sys
from types import SimpleNamespace

MICROPOLIS_WORLD = {
    "world_id": "w_golden", "snapshot_turn": 1200,
    "key": {"city": "kobe", "disasters": True, "game_level": 1, "trunk_seed": 1918374651},
    "settings": {"horizons": [48, 96], "n_continuations": 5, "templates": "all", "interventions": [], "report": {}},
}

# sha256 of each output (gzipped files hashed after decompression, so the zlib build does not matter).
GOLDEN = {
    "micropolis": {
        "arms.jsonl": "fbc4e5992796a6e71602f19c8de13c54ac4e168bb8abe21b5eea3b264c838b07",
        "aux/continuation_series.jsonl.gz": "f5f94c262210dbe7f43bf85bd057d0c092218377c57ef2a219b689221d645a30",
        "aux/trunk_events.jsonl.gz": "6faf58f643404856bb7446df948b422cb96ef148b1c433e882a1fb36a0aff439",
        "aux/trunk_log.jsonl.gz": "5b316692321ac094d25e9efe76e3e803254e9213724841eaa8fbd5ebbbe78b71",
        "questions.jsonl": "398c7f2053f26f8d58a05c9d42f4fc8a27ba1f4b7298387aba40a3b699138709",
        "resolutions.jsonl": "7fc5ec99f8e722a6e62050db12590b0190dac6ceb37c97f270b8499e2db494e7",
        "world_report.json": "fb1bced9271e3ca81a805af18e4296e030e1e98b8eecebbe40d18652f7692cf8",
    },
}


def _digests(files: dict[str, bytes]) -> dict[str, str]:
    return {name: hashlib.sha256(gzip.decompress(data) if name.endswith(".gz") else data).hexdigest()
            for name, data in sorted(files.items())}


def run_micropolis() -> dict[str, str]:
    from fbsim_live.jobs.gen_micropolis import build_world

    files, fields = build_world(SimpleNamespace(key=bytes(32)), MICROPOLIS_WORLD, workers=1, quality={})
    if fields["status"] != "done":
        raise AssertionError(f"golden world not done: {fields}")
    return _digests(files)


RUNS = {"micropolis": run_micropolis}


def check(simulator: str) -> None:
    """Raise AssertionError listing every output whose hash differs from GOLDEN."""
    got, want = RUNS[simulator](), GOLDEN[simulator]
    if got != want:
        lines = [f"  {k}: {want.get(k)} -> {got.get(k)}" for k in sorted(set(got) | set(want)) if got.get(k) != want.get(k)]
        raise AssertionError(f"{simulator} golden run differs (new hashes after the arrow):\n" + "\n".join(lines))


if __name__ == "__main__":
    for name in sys.argv[1:] or list(RUNS):
        check(name)
        print(f"{name}: golden run matches")
