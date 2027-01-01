<p align="center">
    <h3 align="center">Morpher</h3>
    <p align="center">Agentic synthesis of metric-aware database benchmarking transactions</p>
    <p align="center">
        <a href="#introduction">Introduction</a> •
        <a href="#environment">Environment</a> •
        <a href="#usage">Usage</a> •
        <a href="#project-structure">Project Structure</a>
    </p>
</p>

# Introduction

This repository contains the code for the paper "Morpher: Agentic Synthesis of Metric-Aware Database Benchmarking Transactions". Morpher synthesizes transactional workloads that meet user-specified performance metrics in two stages:

1. **Generation**. Given a target for one transaction (latency, CPU utilization or mean memory) and a read-time ratio, an LLM agent generates a transaction and adjusts it against measurements on the database until it meets the target.
2. **Composition**. Given a pool of candidate transactions and a workload requirement (number of clients and targets for TPS, CPU utilization and mean memory), Morpher finds the selection probabilities of the transactions so that the concurrent workload meets the targets.

# Environment

Python 3.12 or later is required. Install the package from the repository root:

```bash
python -m pip install .
```

A PostgreSQL or MySQL database loaded with the benchmark data is also required.

# Usage

## Configuration

Copy the settings template and fill in the model endpoint and the database connection:

```bash
cp config/example.env .env
```

| Setting | Meaning |
|---|---|
| `OPENAI_BASE_URL`, `OPENAI_MODEL`, `OPENAI_API_KEY` | an OpenAI-compatible chat endpoint |
| `OPENAI_REASONING_FORMAT` | `thinking` (DeepSeek), `glm` (GLM) or `gpt` (GPT) |
| `MORPHER_DB_DSN` | connection string of the database |

The parameters of the generation method are in `config.json`: the `latency` section for latency targets and the `resource` section for CPU and memory targets.

## Running

**Generation.** The input is a JSON file with the target; `Input/` contains 20 examples.

```json
{"metric": "cpu", "target": 75, "read_time_ratio": 0.60}
```

```bash
morpher Input/input9.json --output runs/cpu75
```

The output directory contains `output.json` (measured metrics and errors) and `transaction.sql` (the generated transaction).

**Composition.** The input is a candidate pool: a folder with one `.sql` file per transaction and a `metrics.json` with the latency, CPU utilization and memory of each transaction; `Candidate/` contains two examples.

```bash
python -m Composition.composer --pool Candidate/CHBenchmark --dsn "host=<host> port=<port> user=<user> dbname=<database>" --clients 32 --tps 100 --cpu 0.15 --mem 50 --out result.json
```

`--clients` is the number of clients; `--tps`, `--cpu` (fraction of all cores) and `--mem` (MiB) are the targets, at least one of which is required. The output file contains the selection probability of each transaction and the measured metrics.

**Baselines.** Stitcher and PBench take the same arguments:

```bash
python -m Composition.baselines.stitcher --pool Candidate/CHBenchmark --dsn "..." --clients 32 --tps 100 --cpu 0.15 --mem 50 --out stitcher.json
python -m Composition.baselines.pbench --pool Candidate/CHBenchmark --dsn "..." --clients 32 --tps 100 --cpu 0.15 --mem 50 --out pbench.json
```

# Project Structure

```
Morpher/
  src/
    Generation/            transaction generation
    Composition/           workload composition
      baselines/           Stitcher and PBench
  Input/                   example inputs of Generation
  Candidate/               example candidate pools of Composition
    CHBenchmark/           CH-benCHmark queries and TPC-C transactions
    Synthetic/             transactions generated from Input/
  resources/               benchmark schemas and history transactions
  skills/                  skills for generating and adjusting transactions
  config/example.env       template of the model and database settings
  config.json              parameters of the generation method
  tests/
  pyproject.toml
```
