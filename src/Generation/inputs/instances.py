"""Resolve user-supplied instances and the frozen benchmark inputs."""
import ipaddress
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from Generation.tools.config import benchmark_resources, read_env
from Generation.tools.database import engine


@dataclass
class Instances:
    dsns: list[str] = field(repr=False)
    containers: list[str | None]
    history: Path
    lock: Path
    observer: dict = field(default_factory=dict, repr=False)

    inspect_file: str | None = None

    @classmethod
    def load(cls, backend, benchmark, env_file):
        env = {**read_env(Path(env_file)), **os.environ}
        dsns, names = [], []
        for pos, suffix in enumerate(("", "_2", "_3")):
            dsn = env.get("MORPHER_DB_DSN" + suffix)
            container = env.get("MORPHER_DB_CONTAINER" + suffix)
            if not dsn:
                if container:
                    raise ValueError("A container requires its corresponding MORPHER_DB_DSN" + suffix)
                continue
            if len(dsns) != pos or engine(dsn) != backend:
                raise ValueError("Use consecutive DSNs belonging to the selected --backend")
            endpoint = urlsplit(dsn)
            if backend == "mysql" and endpoint.path.lstrip("/") != benchmark:
                raise ValueError("The MySQL DSN must select the requested benchmark database")
            dsns.append(dsn)
            names.append(container or None)
        if not dsns:
            raise ValueError("Set MORPHER_DB_DSN in your .env file or environment")
        if len({(urlsplit(d).hostname, urlsplit(d).port or (5432 if backend == "postgres" else 3306)) for d in dsns}) != len(dsns):
            raise ValueError("Each pool entry must refer to a separate instance")
        observer = {}
        if env.get("MORPHER_MYSQL_OBSERVER_USER"):
            observer = dict(user=env["MORPHER_MYSQL_OBSERVER_USER"], password=env.get("MORPHER_MYSQL_OBSERVER_PASSWORD", ""))
        return cls(dsns, names, benchmark_resources(benchmark) / f"history_{backend}.json",
                   Path(tempfile.gettempdir()) / "morpher-resource-measurement.lock", observer=observer,
                   inspect_file=env.get("MORPHER_CONTAINER_INSPECT_FILE"))

    def require_local(self):
        for dsn in self.dsns:
            host = urlsplit(dsn).hostname
            if host in (None, "localhost"):
                continue
            try:
                if ipaddress.ip_address(host).is_loopback:
                    continue
            except ValueError:
                pass
            raise ValueError("Resource sampling runs on the database host. Use a loopback DSN and set MORPHER_DB_CONTAINER for Docker.")

