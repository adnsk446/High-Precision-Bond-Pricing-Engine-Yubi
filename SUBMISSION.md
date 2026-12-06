Submission Header: Problem 1 – High-Precision Bond Pricing Engine  
Candidate Name: Shaik Maqil Adnan  
Institution & Roll Identifier: VIT, Amaravathi | 23BCE8585  
GitHub Repository Link: https://github.com/adnsk446/High-Precision-Bond-Pricing-Engine-Yubi  
Target Commit Hash: 0476adbff120928ab8f4201e8330dfa4710033f4

---

## 1. Problem Definition
Fixed-income pricing platforms must value heterogeneous bonds (sovereign, corporate, zero-coupon, stubbed issues) deterministically across market conventions (`30/360`, `ACT/360`, `ACT/365`, `ACT/ACT ISDA`, `ACT/ACT ICMA`) and business-day calendars while eliminating floating-point drift, solving Yield-to-Maturity (YTM) reliably, modeling issuance demand elasticity, and scaling batch throughput beyond 100,000 bonds/sec.

## 2. Solution Approach with usecase
**Step-by-Step User Flow:**
1. Construct immutable `BondSpec` term sheets (raw binary `float` inputs rejected) and `HolidayCalendar` rules (`Following`, `Modified Following`).
2. Generate end-of-month-preserving schedules with short/long stubs (`generate_cash_flows`).
3. Price bonds in 34-digit `Decimal` (`price_bond_decimal`) for Clean/Dirty prices, Accrued Interest, Duration, Convexity, and DV01, or invert prices via `solve_ytm`.
4. Evaluate spread-sensitive demand curves, market-clearing price, and revenue-maximizing issuance price via `DemandElasticityEngine`.
5. Execute vectorized portfolio valuations via `price_batch_kernel_numpy` / `price_bonds_batch` (`uv run python -m bond_engine.cli run`).

**Decision Trade-Off:** Separated a 34-digit `Decimal` path from a `float64` NumPy path rather than forcing a single numeric type—preserving exact accounting parity on single trades while reaching multi-million bonds/sec batch throughput.

## 3. User Interface Design
The CLI (`bond_engine.cli`) provides `run` (formatted evaluation table or `--json`) and `benchmark` subcommands reporting portfolio prices, YTM round-trip residuals, simulated demand-elasticity grids, issuance optimization results, and latency/throughput telemetry.

## 4. System Architecture & Technical Approach
* **Domain & Calendar (`models.py`, `calendar.py`):** Frozen dataclasses enforce finite `Decimal` inputs and valid date/frequency bounds; `HolidayCalendar` adjusts coupon payment dates deterministically.
* **Day-Count & Schedules (`day_count.py`, `schedule.py`):** Strategy pattern isolates all five day-count conventions (`ACT/ACT ISDA` splits leap/non-leap year segments; `ACT/ACT ICMA` scales by coupon reference periods). Anchor-relative month arithmetic prevents end-of-month drift.
* **Pricing & YTM (`pricing_decimal.py`, `ytm_solver.py`):** Evaluates $P_{\text{dirty}} = \sum CF_i (1 + y/f)^{-k_i}$ via `Decimal` `ln`/`exp` under `prec=34`. `solve_ytm` uses Newton-Raphson with analytic $dP/dy = -P_{\text{dirty}} D_{\text{Mod}}$ and falls back to bracketed Brent's method on invalid guesses or near-zero derivatives, raising `SolverConvergenceError` on unattainable prices.
* **Elasticity & Batch (`elasticity.py`, `batch_numpy.py`):** Couples configurable simulated demand curves (`ConstantElasticityDemand`, `LogisticSpreadDemand`) with `solve_ytm`. Regular-bond batch pricing uses an $O(1)$ closed-form geometric series in NumPy (zero period loops), with a 2D padded matrix fallback for stubbed portfolios.

## 5. Invariants, Concurrency & Edge Conditions
* **System Invariants:** (1) $P_{\text{dirty}} = P_{\text{clean}} + AI$; (2) Par-bond identity ($c = y$ on coupon date $\Rightarrow P_{\text{clean}} = F$); (3) Price $\rightarrow$ YTM $\rightarrow$ Price round-trip parity ($< 10^{-8}$); (4) $\partial P/\partial y < 0$; (5) Convexity $> 0$; (6) Batch-vs-Decimal parity ($< 10^{-7}$).
* **Edge Cases & Concurrency:** Tests cover leap-year boundaries (`2024-02-29`), month-end rollbacks, zero/negative yields ($y > -f$), short/long stubs, zero-coupon bonds, and non-positive prices. All core functions and frozen dataclasses are stateless and thread-safe.

## 6. Empirical Benchmarks & Performance Metrics
* **Environment & Baseline:** Windows 11, Python 3.12.10, NumPy 2.5.5, 12 CPUs (`benchmarks/run_benchmarks.py`, seeded `rng(42)`, 7 repeats; face `1000`, coupons `3%–11%`, YTM `2%–12%`, `2–59` periods, frequencies `{1,2,4,12}`).
* **Decimal Single-Bond Path (500 evals):** **3,271.7 bonds/sec**.
* **Full Pipeline (`BondSpec` $\rightarrow$ NumPy, $n=2{,}000$):** **16,515.6 bonds/sec**.
* **NumPy Pure Kernel:**
  * $n=1{,}000$: **2,035,830.6 bonds/sec** (p50 `0.491 ms`, p99 `0.546 ms`, `0.258 MiB`)
  * $n=10{,}000$: **4,744,958.5 bonds/sec** (p50 `2.108 ms`, p99 `2.315 ms`, `2.541 MiB`)
  * $n=100{,}000$: **4,220,869.7 bonds/sec** (p50 `23.692 ms`, p99 `33.234 ms`, `25.372 MiB`)
  * $n=500{,}000$: **3,860,315.3 bonds/sec** (p50 `129.523 ms`, p99 `149.308 ms`, `126.843 MiB`)
* **Test Suite:** **204/204 tests pass** (`0.95s`).

## 7. Trade-Off Analysis & Scalability Limits
* **Trade-Off:** Closed-form $O(1)$ NumPy annuities maximize throughput for regular schedules but fall back to a $(B \times M)$ padded matrix when stubs are present.
* **10× Scale Bottleneck:** At 10× scale ($n=5\times 10^6$ bonds or full-pipeline object instantiation), Python `BondSpec` construction (`16.5k/sec`) and contiguous `float64` arrays (`~1.27 GiB`) become bottlenecks.
* **Remediation:** Ingest columnar Arrow/Parquet arrays directly to bypass Python objects, stream in 100k L3-cache chunks, and parallelize schedule extraction across workers.

## 8. AI Assistance Audit Log (Mandatory)
* **Tools Utilized:** Antigravity agentic coding assistant (Google Gemini) for scaffolding, test generation, and optimization.
* **AI Bug Diagnosis & Fix:** In `elasticity.py:optimize_issuance`, initial AI-generated code formatted bisection prices to 8 decimals (`:.8f`) and ran one unimodal golden-section search over $P \cdot \min(Q(P), S)$. Because this objective has a non-differentiable corner at the clearing price $P_{\text{clear}}$, the search skipped the kink and reported `max_proceeds` \$0.0248 below `clearing_price * supply` in `pytest`. **Fix:** Increased precision to `:.12f` / `1e-10` bisection tolerance and split golden-section refinement across $P_{\text{clear}}$.
