# High-Precision Bond Pricing Engine

A deterministic, high-throughput fixed-income valuation engine built for the **Yubi Engineering Campus Challenge (Problem 1)**. It combines 34-digit `Decimal` financial precision for single-bond pricing, Yield-to-Maturity (YTM) root-finding, and issuance elasticity with an $O(1)$-per-bond vectorized `NumPy` kernel capable of valuing millions of bonds per second.

**Candidate:** Shaik Maqil Adnan · **Institution | Reg No.:** VIT,Amaravathi | `23BCE8585`  
**Repository:** https://github.com/adnsk446/High-Precision-Bond-Pricing-Engine-Yubi

---

## One-Command Quickstart

Everything is pinned via `pyproject.toml` and `uv.lock` and runs end-to-end on sample evaluation data in under 5 seconds:

```bash
# Recommended: build/sync locked environment & run end-to-end valuation + benchmarks
uv sync --frozen && uv run python -m bond_engine.cli run
```

Alternative single-command runners:

```bash
# Makefile
make run

# Docker (multi-stage non-root container)
docker build -t yubi-bond-engine . && docker run --rm yubi-bond-engine

# Docker Compose
docker compose up --build
```

> **Windows Note:** If Windows Application Control blocks `.venv\Scripts\*.exe` wrapper shims, invoke commands through `uv run python -m ...` (as shown above and in the `Makefile`).

---

## Architectural Execution Flow

```
BondSpec (Decimal-enforced term sheet) + HolidayCalendar
   │
   ▼
ScheduleGenerator (Following / Modified Following, EOM preservation, Short/Long Stubs)
   │
   ▼
DayCountStrategy (30/360 | ACT/360 | ACT/365 | ACT/ACT ISDA | ACT/ACT ICMA)
   ├──▶ DecimalPricingEngine (34-digit IEEE decimal128) ──▶ YTMSolver (Newton-Raphson + Brent)
   │                                                            │
   │                                                            ▼
   │                                                  DemandElasticityEngine
   └──▶ NumPyBatchPricer (O(1) vectorized float64 kernel + 2D matrix stub fallback)
```

### Repository Structure

```text
yubi-challenge/
├── README.md                 # Architectural flow, quickstart, and run commands
├── SUBMISSION.md             # Concise technical write-up (<= 800 words, PDF template)
├── Dockerfile                # Multi-stage non-root production container
├── docker-compose.yml        # Hardened local container runner
├── Makefile                  # Convenience targets: sync, run, test, bench
├── pyproject.toml            # Project metadata, pinned constraints, pytest config
├── uv.lock                   # Reproducible dependency lockfile
├── benchmarks/
│   └── run_benchmarks.py     # Reproducible throughput, latency, and memory suite
├── src/bond_engine/
│   ├── models.py             # Frozen validated domain dataclasses (rejects raw floats)
│   ├── calendar.py           # Holiday calendar & Following / Modified Following rules
│   ├── day_count.py          # Pluggable DayCountStrategy implementations (5 conventions)
│   ├── schedule.py           # Coupon/principal schedule builder with stub handling
│   ├── pricing_decimal.py    # 34-digit Decimal DCF, Clean/Dirty, Duration, Convexity, DV01
│   ├── ytm_solver.py         # Newton-Raphson primary solver + Brent fallback
│   ├── elasticity.py         # Demand curves, elasticity, clearing & optimal issuance price
│   ├── batch_numpy.py        # Vectorized float64 batch pricing & risk kernel
│   ├── pipeline.py           # End-to-end portfolio evaluation & benchmark orchestrator
│   ├── cli.py                # CLI (`run`, `benchmark`, `--json`)
│   └── exceptions.py         # Explicit domain and convergence error hierarchy
└── tests/                    # 204 unit, edge-case, integration, and invariant tests
```

---

## Verification & Benchmarks

### Run Automated Tests (204 tests: Unit, Edge-Case & Financial Invariants)

```bash
uv run python -m pytest -v
```

Verified financial invariants:
1. **Clean/Dirty Identity:** $P_{\text{dirty}} = P_{\text{clean}} + AI$
2. **Par Bond Rule:** Coupon Rate $=$ YTM on coupon date $\implies P_{\text{clean}} = \text{Face Value}$
3. **Price–YTM Round-Trip:** $\text{Price} \rightarrow \text{YTM} \rightarrow \text{Price}$ parity ($< 10^{-8}$)
4. **Monotonicity:** Strictly negative $\partial P / \partial y$ ($\text{ModDur} > 0$, $\text{DV01} > 0$)
5. **Positive Convexity:** $\partial^2 P / \partial y^2 > 0$
6. **Batch Parity:** Vectorized `NumPy` outputs match `Decimal` within `float64` tolerance ($< 10^{-7}$)

### Run Standalone Benchmarks

```bash
uv run python benchmarks/run_benchmarks.py
```

Measured on **Windows 11 · Python 3.12.10 · NumPy 2.5.5 · 12 CPUs** (`rng(42)`, 7 repeats):

| Execution Path | Batch Size | Throughput (bonds/sec) | p50 Latency | p99 Latency | Peak Traced Memory |
|---|---:|---:|---:|---:|---:|
| Decimal Single-Bond Core | 500 | 3,271.7 | — | — | — |
| Full Pipeline (`BondSpec` → NumPy) | 2,000 | 16,515.6 | — | — | — |
| Vectorized NumPy Kernel | 1,000 | 2,035,830.6 | 0.491 ms | 0.546 ms | 0.258 MiB |
| Vectorized NumPy Kernel | 10,000 | 4,744,958.5 | 2.108 ms | 2.315 ms | 2.541 MiB |
| Vectorized NumPy Kernel | 100,000 | 4,220,869.7 | 23.692 ms | 33.234 ms | 25.372 MiB |
| Vectorized NumPy Kernel | 500,000 | 3,860,315.3 | 129.523 ms | 149.308 ms | 126.843 MiB |
