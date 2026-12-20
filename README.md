# LeetArch

**CPU-cache-friendly, `<= 1M` parameter neural architecture Online Judge (OJ).**

LeetArch is an open benchmark where independent researchers, students, and autonomous AI Coding Agents design novel sequence architectures under a single hard cap (`1,000,000` parameters, `<= 4 MiB` weights), evaluated on free 2-core CPUs with deterministic programmatic verifiers and a blind Full-$S_{256}$ byte-permutation cipher.

- **Live Leaderboard**: [https://jachinshen.github.io/leetarch/](https://jachinshen.github.io/leetarch/)
- **Whitepaper**: [`leetarch_whitepaper.md`](leetarch_whitepaper.md)
- **Agent Protocol**: [`AGENT.md`](AGENT.md)

## Quick Start

Only `numpy>=1.24` is required to run the judge and all three built-in neutral baselines. Optional frameworks (`torch`, `jax`, `tinygrad`, C/Rust SIMD) are fully supported inside your `Solution`.

```bash
pip install -r requirements.txt

# 1. Fast plaintext diagnostic on a single problem
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 leetarch.py dev --problem P04 --fast

# 2. Fast compliance & anti-cheat pre-check (isolated subprocess + Full-S_256 cipher)
python3 leetarch.py audit submissions/solution.py

# 3. Full blind evaluation producing signed scorecard.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 leetarch.py submit submissions/solution.py --fast
```

## Problems (v1.0 — Equal-Weight 100-Point Average)

| ID | Task | Core Capability | Special Slice |
| :--- | :--- | :--- | :--- |
| **P01** | `Carry-Addition` | Big-endian addition & carry chains | 4-digit zero-shot OOD |
| **P02** | `Precedence-Math` | Arithmetic, nested parens, fractions, linear eq | `DualExact` paren flip |
| **P03** | `Key-Value-Ledger` | Multi-line ledger & repeated key overwrites | 2.5x long ledger OOD |
| **P04** | `Schema-JSON` | Bilingual instructions -> strict 2-space multiline JSON | Noisy stream + RLVR + `DualExact` |
| **P05** | `Closed-Loop-Tool` | Two-turn sandbox query + diff restock/confirm | Counterfactual `DualExact` |
| **P06** | `Fast-Rule-Distill` | Zero-shot rule following & bare self-distillation | `RuleFlip` + unseen API + 100-step distill |

## Hard Limits (`judge_config.json`)

| Limit | Value | Status on Violation |
| :--- | :--- | :--- |
| Max exported parameters | `1,000,000` scalars (`<= 4 MiB`) | `PLE` |
| Cipher isomorphism / sandbox / dtype | Full-$S_{256}$ bijection, no `eval`/`re`/`json` in inference | `CLE` |
| Training CPU budget | `45s` (`fast`) / `180s` (`standard`) per problem | `TLE` |
| Inference CPU budget | `20s` per problem test set | `TLE` |
| Peak process RSS | `2,048 MB` | `MLE` |

## How to Submit Your Design

1. Fork this repository and create a new branch.
2. Put your architecture in `submissions/<your_name>_<arch>.py` (or edit `submissions/solution.py`) implementing `Solution`:
   - `fit(self, env: ProblemEnv) -> None`
   - `export_weights(self) -> dict[str, np.ndarray]`
   - `load_weights(self, weights: dict[str, np.ndarray]) -> None`
   - `predict_packed(self, prompts: PackedByteBatch, max_new_bytes: int) -> PackedByteBatch`
3. Run `python3 leetarch.py audit submissions/<your_file>.py` locally to verify compliance.
4. Open a Pull Request! Do **not** modify `leetarch/`, `problems/`, `judge_config.json`, or `.github/workflows/`.
5. GitHub Actions automatically runs the blind judge on your PR and outputs a signed `scorecard.json`.

Accepted results are appended to [`leaderboard/leaderboard.json`](leaderboard/leaderboard.json) and rendered live on [https://jachinshen.github.io/leetarch/](https://jachinshen.github.io/leetarch/).

## Built-in Neutral Baselines (`V_ALIGN = 264`, Pure NumPy)

- `baselines/baseline_rope_tf.py` — Pre-LN RoPE Transformer (~251K params)
- `baselines/baseline_mingru.py` — Minimal Gated Recurrent Unit MinGRU (~248K params)
- `baselines/baseline_dilated_conv.py` — Multi-scale Causal Dilated Gated ConvNet (~251K params)

## Running the Judge Self-Test Suite

```bash
pytest tests/test_leetarch_oj.py -v
```

## License

MIT
