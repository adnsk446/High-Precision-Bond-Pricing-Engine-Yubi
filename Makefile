.PHONY: sync run test bench

sync:
	uv sync --frozen

run:
	uv run python -m bond_engine.cli run

test:
	uv run python -m pytest -v

bench:
	uv run python benchmarks/run_benchmarks.py
