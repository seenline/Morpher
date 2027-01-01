"""Generate and measure a transaction for a primary target and a read-time ratio."""
import argparse
import sys
from pathlib import Path

from Generation.inputs.instances import Instances
from Generation.selection.output import sql_script
from Generation.inputs.target import validate_target
from Generation.tools.config import load_model
from Generation.tools.json_io import load, save
from Generation.workflow import generate

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON with metric, target and read_time_ratio")
    parser.add_argument("--output", "-o", type=Path, required=True, help="new run directory")
    parser.add_argument("--backend", choices=("postgres", "mysql"), default="postgres")
    parser.add_argument("--benchmark", choices=("chbenchmark", "tpcds", "hybench"), default="chbenchmark")
    parser.add_argument("--env", type=Path, help="model and database settings (default: ./.env)")
    parser.add_argument("--seed", type=int, default=42000)
    args = parser.parse_args(argv)
    try:
        target = validate_target(load(args.input))
        if target["metric"] != "latency" and sys.platform != "linux":
            parser.error("CPU and memory generation run on the Linux database host (local clocks and samplers)")
        env_file = args.env or Path.cwd() / ".env"
        args.instances = Instances.load(args.backend, args.benchmark, env_file)
        model = load_model(env_file if args.env or env_file.exists() else None)
        args.output.mkdir(parents=True, exist_ok=False)
    except (KeyError, TypeError, OSError, ValueError) as exc:
        parser.error(str(exc))
    raw_dir = args.output / "raw"
    raw_dir.mkdir()
    save(args.output / "input.json", target)
    context = {"backend": args.backend, "benchmark": args.benchmark, "model": model.model, "seed": args.seed}
    try:
        result = generate(target, model, args.instances, args.backend, args.benchmark, args.seed, raw_dir)
        result.update(input=target, context=context)
        if result["transaction"]:
            (args.output / "transaction.sql").write_text(sql_script(result["transaction"]["sql"]), encoding="utf-8")
        save(args.output / "output.json", result)
    except Exception as exc:
        save(args.output / "failure.json", {"input": target, "context": context, "error_type": type(exc).__name__})
        raise
    print(f"{result['engine_status']}  {args.output / 'output.json'}")
    return 0 if result["transaction"] else 2
