"""End-to-end integration tests for the CLI and evaluation pipeline."""

import json

from bond_engine.cli import main


def test_cli_run_json_end_to_end(capsys) -> None:
    exit_code = main(["run", "--json"])
    assert exit_code == 0
    captured = capsys.readouterr()
    data = json.loads(captured.out)

    assert len(data["portfolio_valuations"]) == 5
    for row in data["portfolio_valuations"]:
        assert float(row["ytm_roundtrip_abs_err"]) < 1e-9
    assert len(data["demand_elasticity_grid"]) == 5
    assert float(data["issuance_optimization"]["market_clearing_price"]) > 0
    assert data["benchmarks"]["numpy_kernel_batches"][-1]["throughput_bonds_per_sec"] > 0
