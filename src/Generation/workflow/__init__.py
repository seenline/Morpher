"""Route a validated target to its generation, refinement and confirmation loop."""
from Generation.tools.config import benchmark_resources, config_file
from Generation.selection.output import latency_output, resource_output

def generate(target, model, instances, backend, benchmark, seed, raw_dir):
    """Run the specialized controller and return the same public output format."""
    if target["metric"] == "latency":
        return latency_output(_latency(target, model, instances, benchmark, seed, raw_dir), target)
    return resource_output(_resources(target, model, instances, backend, benchmark, seed, raw_dir), target)


def _latency(target, model, instances, benchmark, seed, raw_dir):
    from Generation.workflow.latency_policy import load_settings
    from Generation.workflow.latency import run_focused

    dsns = instances.dsns
    settings = load_settings(config_file(), llm_api_key=model.api_key,
                             llm_base_url=model.base_url, llm_model=model.model, scorer_model=model.model,
                             database_schema=benchmark, sandbox_dsn=dsns[0], database_pool_dsns=";".join(dsns))
    return run_focused(target_latency_sec=target["target"], target_read_time_ratio=target["read_time_ratio"],
                       schema_path=benchmark_resources(benchmark) / "schema.sql",
                       history_path=instances.history,
                       output_path=raw_dir / "native.json",
                       seed=seed, settings=settings)


def _resources(target, model, instances, backend, benchmark, seed, raw_dir):
    from Generation.workflow.resource_policy import ResourceConfig
    from Generation.range_tuning.resource_response import Objective
    from Generation.workflow.resources import ResourceMorpher

    metric = target["metric"]
    if metric == "memory" and backend == "mysql":
        metric = "session_memory"
    ratio = target["read_time_ratio"]
    objective = Objective(metric, target["target"], ratio, ratio)
    engine = ResourceMorpher(model, ResourceConfig.load(config_file()), objective, instances,
                             benchmark, raw_dir, seed, backend=backend)
    return engine.run()
