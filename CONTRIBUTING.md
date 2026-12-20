# Contributing to LeetArch

This guide covers how to submit a neural network architecture (`<= 1,000,000` parameters) to the official LeetArch leaderboard.

## 1. Repository Setup

```bash
git clone https://github.com/JachinShen/LeetArch.git
cd LeetArch

# Option A: Python + pip (PyTorch CPU)
pip install -r requirements-torch.txt

# Option B: NixOS / Nix Flakes
nix develop
```

## 2. Submission Layout

Create a dedicated directory under `submissions/<your-submission-id>/` containing two files:

- `submissions/<your-submission-id>/solution.py` — defines `class Solution` implementing:
  - `fit(self, env: ProblemEnv) -> None`
  - `export_weights(self) -> dict[str, np.ndarray]`
  - `load_weights(self, weights: dict[str, np.ndarray]) -> None`
  - `predict_packed(self, prompts: PackedByteBatch, max_new_bytes: int) -> PackedByteBatch`
- `submissions/<your-submission-id>/meta.json` — submission metadata:

```json
{
  "id": "alice-looped-tf",
  "name": "Looped-RoPE-TF (640K)",
  "author": "alice",
  "architecture": "Weight-tied 4x Looped Pre-LN RoPE + QK-Norm",
  "framework": "PyTorch (CPU)",
  "category": "community",
  "description": "4-step weight-tied looped Transformer with QK-Norm and online RLVR."
}
```

## 3. Rules & Hard Limits (`judge_config.json`)

- **Exported parameters**: `<= 1,000,000` total scalars and `<= 4,194,304` bytes (`4 MiB`), pure numeric/bool `np.ndarray` (`PLE` on violation).
- **Blind Full-$S_{256}$ cipher & sandbox**: Never hardcode ASCII byte offsets, `\n` splitting, regex, `json`, `eval`, or `env.problem_id` branches. Official inference runs in a fresh stateless subprocess (`CLE` on violation).
- **Standard compute budget** (GitHub Actions `ubuntu-24.04`, 4 vCPU, `OMP_NUM_THREADS=4`):
  - Training: `600s` CPU time per problem (~2.5 min wall time on 4 threads)
  - Inference: `<= 120s` CPU time per problem
  - Peak RSS: `<= 2,048 MiB`
  - Quotas per problem: `60,000` training samples, `15,000` verifier calls, `2,400` bare distillation samples (`P06`).
- **Protected files**: PRs must **not** modify `leetarch/`, `problems/`, `scripts/`, `judge_config.json`, `leaderboard/`, `docs/`, or `.github/workflows/`.

## 4. Local Development & Pre-Check

```bash
# Single-problem plaintext diagnostic (outputs logs/dev_P04_report.json)
python3 leetarch.py dev --problem P04 --fast

# Fast compliance & Full-S_256 cipher audit
python3 leetarch.py audit submissions/<your-submission-id>/solution.py

# Full local blind evaluation (add --fast for 60s/problem smoke test)
python3 leetarch.py submit submissions/<your-submission-id>/solution.py
```

## 5. Opening a Pull Request

1. Push your branch and open a Pull Request targeting `main`.
2. GitHub Actions automatically runs:
   - Protected-file integrity check + `pytest tests/test_leetarch_oj.py` + `audit`
   - 6-way parallel `Standard` blind evaluation across `P01–P06` on standardized `ubuntu-24.04` (4 vCPU) runners (~3–4 min wall time)
   - Automated PR comment with your full signed `scorecard.json` breakdown
3. Once merged, your CI-verified score is published to `leaderboard/leaderboard.json` and deployed to [https://jachinshen.github.io/LeetArch/](https://jachinshen.github.io/LeetArch/).

For autonomous AI Coding Agents, see [`AGENT.md`](AGENT.md).
