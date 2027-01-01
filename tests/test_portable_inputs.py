"""Check the six packaged input bundles without API or database credentials."""
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from Generation.inputs.history import load_history
from Generation.inputs.instances import Instances
from Generation.inputs.schema import load_schema
from Generation.tools.config import benchmark_resources


class PortableInputs(unittest.TestCase):
    def test_single_instance_finds_its_own_history_and_schema(self):
        for backend, scheme in (("postgres", "postgresql"), ("mysql", "mysql")):
            for benchmark in ("chbenchmark", "hybench", "tpcds"):
                with self.subTest(backend=backend, benchmark=benchmark):
                    dsn = f"{scheme}://user@127.0.0.1/{benchmark}"
                    with patch.dict(os.environ, {"MORPHER_DB_DSN": dsn}, clear=True):
                        pool = Instances.load(backend, benchmark, Path("unused.env"))
                    self.assertEqual(pool.dsns, [dsn])
                    self.assertEqual(pool.history.name, f"history_{backend}.json")
                    self.assertTrue(load_history(pool.history))
                    self.assertEqual(load_schema(benchmark_resources(benchmark) / "schema.sql").schema_name, benchmark)

    def test_missing_first_instance_is_reported(self):
        with patch.dict(os.environ, {"MORPHER_DB_DSN_2": "postgresql://localhost/chbenchmark"}, clear=True):
            with self.assertRaisesRegex(ValueError, "consecutive"):
                Instances.load("postgres", "chbenchmark", Path("unused.env"))

