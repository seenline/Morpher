"""Resident Linux /proc sampler, launched in the database PID namespace."""
import json
import os
import selectors
import sys
import time
from pathlib import Path


def process_stat(directory):
    fields = (directory / "stat").read_text().rsplit(")", 1)[1].split()
    return int(fields[19]), int(fields[11]) + int(fields[12])


def main():
    options = json.loads(sys.stdin.readline())
    directory = Path("/proc") / str(int(options["pid"]))
    interval = options["interval_ms"] / 1000
    identity, _ = process_stat(directory)
    ticks = os.sysconf("SC_CLK_TCK")
    source = "schedstat"
    try:
        if int((directory / "schedstat").read_text().split()[0]) <= 0:
            source = "stat"
    except OSError:
        source = "stat"

    def cpu_ns():
        current, cpu_ticks = process_stat(directory)
        if current != identity:
            raise RuntimeError("Backend process identity changed")
        if source == "schedstat":
            return int((directory / "schedstat").read_text().split()[0])
        return round(cpu_ticks * 1_000_000_000 / ticks)

    def sample():
        before = time.monotonic_ns()
        for line in (directory / "status").read_text().splitlines():
            if line.startswith("RssAnon:"):
                return [(before + time.monotonic_ns()) // 2, int(line.split()[1])]
        raise RuntimeError("RssAnon is unavailable")

    def emit(value):
        print(json.dumps(value, separators=(",", ":")), flush=True)

    emit({"event": "ready", "pid": options["pid"], "start_ticks": identity,
          "cpu_source": source, "clock_ticks_per_sec": ticks})
    selector = selectors.DefaultSelector()
    selector.register(sys.stdin, selectors.EVENT_READ)
    active = None
    samples = []
    deadline = 0.
    while True:
        timeout = max(0., deadline - time.monotonic()) if active else None
        if selector.select(timeout):
            line = sys.stdin.readline()
            if not line:
                break
            command = json.loads(line)["command"]
            if command == "quit":
                break
            if command == "start":
                if active:
                    raise RuntimeError("Sampling interval already active")
                active = {"cpu_start_ns": cpu_ns(), "start_ns": time.monotonic_ns()}
                samples = [sample()]
                deadline = time.monotonic() + interval
                emit({"event": "started"})
            elif command == "stop":
                if not active:
                    raise RuntimeError("Sampling interval is inactive")
                samples.append(sample())
                emit({"event": "stopped", **active, "end_ns": time.monotonic_ns(),
                      "cpu_end_ns": cpu_ns(), "samples": samples})
                active = None
                samples = []
            else:
                raise ValueError("Unknown sampler command")
        if active and time.monotonic() >= deadline:
            samples.append(sample())
            deadline = time.monotonic() + interval


if __name__ == "__main__":
    main()
