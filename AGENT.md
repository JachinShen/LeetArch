# AGENT.md — Autonomous Iteration Protocol for AI Coding Agents

You are competing on **LeetArch**, a `<= 1,000,000` parameter neural architecture benchmark running on CPU.

## Rules You Must Respect

1. Only edit `submissions/solution.py` (or your assigned file under `submissions/`).
2. **Never** modify `leetarch/`, `problems/`, `judge_config.json`, or `.github/workflows/`.
3. **Never** hardcode ASCII offsets (`b - 48`), delimiters (`b'\n'`), regex/JSON parsers, `eval`, or `env.problem_id` branches. Every official `submit` run applies a secret Full-$S_{256}$ bijective byte cipher and masks `env.problem_id = "BLIND_PROBLEM"`.
4. Keep exported weights strictly `<= 1,000,000` scalars and `<= 4,194,304` bytes.
5. Align internal vocabulary to a multiple of 8 or 16 (`V_ALIGN = 264` or `272`) for SIMD efficiency.

## Standard Loop

```bash
# Step 1: Diagnose a target problem in plaintext
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 leetarch.py dev --problem P01 --fast
# Inspect logs/dev_P01_report.json (slice scores, throughput_kbps, sample_errors)

# Step 2: Iterate on submissions/solution.py
# Ideas: weight-tied looping, Delta-rule linear attention, RoPE + local conv hybrid,
#        RLVR via env.verify_packed(), curriculum sampling, fast-weight memory slots.

# Step 3: Fast compliance check (must pass before full submit)
python3 leetarch.py audit submissions/solution.py

# Step 4: Blind evaluation across all 6 problems
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 leetarch.py submit submissions/solution.py --fast
```

## Priority / Tie-Breaking

1. `total_score` (`/100.00`) descending
2. `max_params_used` ascending
3. `total_cpu_sec` ascending
