"""Python 3.8 compatible, network-free experiment journal for the reporter."""

import json
import math
import os
import time
import uuid
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False, default=str)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(str(temporary), str(path))


class SwanLabSpool:
    """One writer per experiment; only global rank zero may create a journal."""

    def __init__(self, directory, metadata, rank=0):
        self.stream = None
        self.finished = False
        if rank != 0:
            return
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        # A directory identifies one immutable experiment. Recovery is done by
        # restarting the reporter, never by overwriting the training journal.
        metadata_path = self.directory / "metadata.json"
        with metadata_path.open("x", encoding="utf-8") as stream:
            self.metadata = dict(metadata, run_id=uuid.uuid4().hex[:21],
                                 created_at=time.time(), schema_version=1)
            json.dump(self.metadata, stream, ensure_ascii=False, allow_nan=False, default=str)
            stream.write("\n")
            stream.flush()
        self.stream = (self.directory / "events.jsonl").open("a", encoding="utf-8")

    def append(self, event):
        if self.stream is None:
            return
        record = dict(event, timestamp=time.time(), run_id=self.metadata["run_id"])
        self.stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self.stream.flush()

    def log(self, iteration, metrics, elapsed_seconds):
        # JSON does not define NaN/Inf. Preserve their names in a separate field
        # without poisoning all the finite metrics in the same iteration.
        finite = {}
        nonfinite = {}
        for key, value in metrics.items():
            number = float(value)
            if math.isfinite(number):
                finite[key] = number
            else:
                nonfinite[key] = str(number)
        self.append({"type": "metrics", "iteration": int(iteration),
                     "metrics": finite, "nonfinite_metrics": nonfinite,
                     "elapsed_seconds": elapsed_seconds})

    def checkpoint(self, path):
        self.append({"type": "checkpoint", "path": str(Path(path).resolve())})

    def console(self, iteration, text):
        self.append({"type": "console", "iteration": int(iteration), "text": text})

    def finish(self, status="success", error=None):
        if self.stream is None or self.finished:
            return
        try:
            self.append({"type": "end", "status": status, "error": error})
        finally:
            self.stream.close()
            self.stream = None
            self.finished = True
