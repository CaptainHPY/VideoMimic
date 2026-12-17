#!/usr/bin/env python3
"""Tail a training journal in a separate Python >=3.9 environment.

The JSONL journal is the source of truth. An SDK log() call only queues data;
submitted_offset is deliberately NOT used as a cloud acknowledgement. After an
unclean exit, replay unconfirmed data offline and range-sync it to the same run
before starting another live session. This also backfills holes below the
server's last step, which ordinary SDK resume would otherwise skip.
"""

import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import signal
import sys
import time


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def load_json(path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def events(path, offset=0, limit=None):
    """Yield complete records with byte offsets; a partial tail is never consumed."""
    if not path.exists():
        return
    with path.open("rb") as stream:
        stream.seek(offset)
        while limit is None or stream.tell() < limit:
            line = stream.readline()
            if not line or not line.endswith(b"\n"):
                return
            if limit is not None and stream.tell() > limit:
                return
            yield stream.tell(), json.loads(line)


def require_sdk():
    version = importlib.metadata.version("swanlab")
    release = tuple(int(part) for part in version.split(".")[:3])
    if not (release >= (0, 10, 3) and release < (0, 11, 0)):
        raise RuntimeError("Install swanlab>=0.10.3,<0.11 in the reporting environment; "
                           f"found {version}")
    import swanlab
    return swanlab


def checked_finish(sdk, run, status="success", error=None):
    """Check the SDK core acknowledgement instead of trusting finish()'s None.

    SwanLab 0.10.x logs a failed confirmation rather than raising. Keep this
    compatibility shim isolated and fail closed if that protocol changes.
    """
    core = run._core
    original = core.confirm_run_finish
    confirmations = []

    def confirm():
        response = original()
        confirmations.append(response)
        return response

    core.confirm_run_finish = confirm
    try:
        sdk.finish(state=status, error=error)
    finally:
        core.confirm_run_finish = original
    if not confirmations or not confirmations[-1].success:
        message = confirmations[-1].message if confirmations else "no core acknowledgement"
        raise RuntimeError(f"SwanLab finish was not confirmed: {message}")


def checked_sync(sdk, directory, metadata):
    """Range replay with an explicit success response (SDK 0.10.3 core protocol).

    The public sync() function also returns None on a failed final confirmation.
    Use the same core protocol as the SDK CLI so the source cursor is advanced
    only after confirmation, never after merely handing records to a queue.
    """
    from swanlab.proto.swanlab.grpc.core.v1.sync_pb2 import DeliverSyncStartRequest, SyncRange
    from swanlab.sdk.cmd.login import login_raw
    from swanlab.sdk.internal import impl
    from swanlab.sdk.internal.core_python import client
    from swanlab.sdk.internal.settings import create_settings

    settings = create_settings()
    if not client.exists():
        if not settings.api_key:
            raise RuntimeError("SwanLab credentials missing; run swanlab login in swanlab_report")
        login_raw(settings.api_key, host=settings.api_host, print_welcome=False)
    run_id = metadata["run_id"]
    core = impl.create_core_sync()
    sync_range = SyncRange(start_step=0)
    # A step-only range skips terminal records in SDK 0.10.x. Include the
    # replay run's full time range so printed training logs are backfilled too.
    # The SDK treats epoch zero as "unset", so use the first second after it.
    sync_range.start_time.FromSeconds(1)
    response = core.deliver_sync_start(DeliverSyncStartRequest(
        core_settings=settings.to_core_proto(run_id, Path(directory)),
        project=metadata["project"], workspace=metadata.get("workspace"),
        id=run_id, range=sync_range,
    ))
    if not response.success:
        raise RuntimeError(response.message)
    response = core.deliver_sync_flush()
    if not response.success:
        raise RuntimeError(response.message)
    response = core.confirm_sync_finish()
    if not response.success:
        raise RuntimeError(response.message)


def init_run(sdk, metadata, directory, mode):
    return sdk.init(project=metadata["project"], workspace=metadata.get("workspace"),
                    experiment_name=metadata["name"], description=metadata.get("description") or None,
                    config=metadata["config"], id=metadata["run_id"], resume="allow",
                    mode=mode, logdir=str(directory / "sdk"))


def deliver(sdk, event, run_id, upload_checkpoints=True):
    if event.get("run_id") != run_id:
        raise ValueError("Journal contains an event from a different experiment")
    kind = event["type"]
    if kind == "metrics":
        metrics = dict(event["metrics"])
        metrics["Perf/elapsed_seconds"] = event["elapsed_seconds"]
        sdk.log(metrics, step=event["iteration"])
    elif kind == "console":
        # SwanLab captures this process's stdout, not the training process's.
        # Replay the original per-iteration text under the active SDK run so it
        # appears in the experiment's terminal logs (also during recovery).
        print(event["text"], flush=True)
    elif kind == "checkpoint" and upload_checkpoints:
        checkpoint = Path(event["path"])
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint missing; restore it or use --no-checkpoints: {checkpoint}")
        saved = sdk.save(str(checkpoint), base_path=str(checkpoint.parent), policy="now")
        if not saved:
            raise RuntimeError(f"SDK did not accept checkpoint: {checkpoint}")
    elif kind not in ("checkpoint", "end"):
        raise ValueError(f"Unknown journal event: {kind}")


def recover(sdk, directory, metadata, state, upload_checkpoints):
    """Rebuild unconfirmed SDK buffers from the flushed source, including lost tails."""
    source = directory / "events.jsonl"
    limit = source.stat().st_size if source.exists() else 0
    start = state["confirmed_offset"]
    if start >= limit:
        return
    print(f"Replaying unconfirmed journal bytes {start}..{limit}", flush=True)
    run = init_run(sdk, metadata, directory, "offline")
    last_event = None
    offset = start
    try:
        for offset, event in events(source, start, limit):
            deliver(sdk, event, metadata["run_id"], upload_checkpoints)
            last_event = event
        terminal = last_event if last_event and last_event["type"] == "end" else {}
        checked_finish(sdk, run, terminal.get("status", "success"), terminal.get("error"))
    finally:
        if run.alive:
            checked_finish(sdk, run, "aborted")
    checked_sync(sdk, run.dir, metadata)
    state.update(confirmed_offset=offset, submitted_offset=offset,
                 cloud_complete=bool(terminal), recovery_directory=str(run.dir))
    atomic_json(directory / "progress.json", state)


def report(args, sdk):
    directory = args.spool_dir.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    # flock is released by the OS even after SIGKILL; two reporters must never
    # race on the same run, cursor, or SDK buffers.
    lock = (directory / "reporter.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise RuntimeError(f"Another reporter is already using {directory}")
    try:
        return follow(args, sdk, directory)
    finally:
        lock.close()


def follow(args, sdk, directory):
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, stop)
    metadata_path = directory / "metadata.json"
    while not stopping:
        try:
            metadata = load_json(metadata_path)
        except json.JSONDecodeError:
            metadata = None  # producer may still be writing initial metadata
        if metadata is not None:
            break
        if (directory / "producer_done.json").exists():
            print("Training ended before creating a journal.", flush=True)
            return 0
        time.sleep(args.poll_interval)
    else:
        return 0

    progress_path = directory / "progress.json"
    state = load_json(progress_path, {
        "run_id": metadata["run_id"], "confirmed_offset": 0,
        "submitted_offset": 0, "cloud_complete": False, "session_started": False,
    })
    if state["run_id"] != metadata["run_id"]:
        raise ValueError("Progress file belongs to a different experiment")
    source = directory / "events.jsonl"
    if source.exists() and source.stat().st_size < state["confirmed_offset"]:
        raise ValueError("Journal was truncated below the confirmed cursor")

    while not stopping:
        run = None
        try:
            if args.mode == "online" and state["session_started"]:
                recover(sdk, directory, metadata, state, not args.no_checkpoints)
                if state["cloud_complete"]:
                    return 0
            run = init_run(sdk, metadata, directory, args.mode)
            # SDK init installs its own SIGINT handler; restore ours for drain.
            signal.signal(signal.SIGINT, stop)
            signal.signal(signal.SIGTERM, stop)
            state.update(session_started=True, cloud_complete=False, sdk_directory=str(run.dir))
            atomic_json(progress_path, state)
            offset = state["confirmed_offset"]
            terminal = {}
            while not stopping:
                for next_offset, event in events(source, offset):
                    deliver(sdk, event, metadata["run_id"], not args.no_checkpoints)
                    offset = next_offset
                    state["submitted_offset"] = offset
                    atomic_json(progress_path, state)
                    if event["type"] == "end":
                        terminal = event
                if terminal or args.once or (directory / "producer_done.json").exists():
                    # Reread after observing producer completion: its final
                    # record could have arrived just after the EOF above.
                    for next_offset, event in events(source, offset):
                        deliver(sdk, event, metadata["run_id"], not args.no_checkpoints)
                        offset = next_offset
                        if event["type"] == "end":
                            terminal = event
                    break
                time.sleep(args.poll_interval)
            # A requested reporter stop also drains the complete records already
            # on disk. Training may still continue independently afterwards.
            for next_offset, event in events(source, offset):
                deliver(sdk, event, metadata["run_id"], not args.no_checkpoints)
                offset = next_offset
                if event["type"] == "end":
                    terminal = event
            status = terminal.get("status", "aborted")
            checked_finish(sdk, run, status, terminal.get("error"))
            run = None
            state["submitted_offset"] = offset
            if args.mode == "online":
                complete = bool(terminal or (directory / "producer_done.json").exists())
                state.update(confirmed_offset=offset, cloud_complete=complete)
            else:
                state["offline_complete"] = True
            atomic_json(progress_path, state)
            return 0
        except Exception as exc:
            print(f"SwanLab upload pending: {exc}. Local journal retained; retrying.",
                  file=sys.stderr, flush=True)
            if run is not None and getattr(run, "alive", False):
                try:
                    checked_finish(sdk, run, "aborted")
                except Exception as finish_error:
                    print(f"SwanLab finish pending: {finish_error}", file=sys.stderr, flush=True)
            if args.once:
                return 1
            # Do not consume a new source line until recovery has succeeded.
            deadline = time.monotonic() + args.retry_interval
            while not stopping and time.monotonic() < deadline:
                time.sleep(min(0.5, args.retry_interval))
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spool-dir", required=True, type=Path)
    parser.add_argument("--poll-interval", type=float, default=1.0)
    parser.add_argument("--retry-interval", type=float, default=10.0)
    parser.add_argument("--mode", choices=("online", "offline"), default="online")
    parser.add_argument("--once", action="store_true", help="Drain current backlog, then exit.")
    parser.add_argument("--no-checkpoints", action="store_true", help="Upload metrics only.")
    args = parser.parse_args()
    if args.poll_interval <= 0 or args.retry_interval <= 0:
        parser.error("Intervals must be positive")
    return report(args, require_sdk())


if __name__ == "__main__":
    sys.exit(main())
