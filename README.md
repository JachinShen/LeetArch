# LeetArch

**A CPU-only, `<= 1,000,000` parameter Online Judge for neural architecture design.**

- **Official Leaderboard & Site**: [https://jachinshen.github.io/LeetArch/](https://jachinshen.github.io/LeetArch/)
- **Technical Whitepaper**: [`leetarch_whitepaper.md`](leetarch_whitepaper.md)
- **AI Coding Agent Protocol**: [`AGENT.md`](AGENT.md)

## Why LeetArch?

Comparing sequence architectures usually requires expensive GPU clusters and massive corpora, where small perplexity changes rarely predict algorithmic generalization. LeetArch isolates architectural inductive bias under a single parameter cap (`<= 1,000,000` scalars, `<= 4 MiB` weights — small enough to stay resident in CPU L2/L3 cache), deterministic programmatic verifiers across six tasks (`P01–P06`), and a **Full-$S_{256}$ bijective byte-permutation blind cipher** that defeats rule-based scripts.

Official leaderboard rankings are **exclusively CI-verified** on standardized GitHub Actions `ubuntu-24.04` (4-vCPU, 16 GB RAM) runners using a 6-way parallel evaluation matrix so `Total CPU` time and the `600s CPU/problem` Standard budget (~2.5 min wall time per problem) are strictly apples-to-apples comparable.

## Official Baselines (Production Transformer Lineage, PyTorch CPU, `V_ALIGN = 264`)

| Baseline | File | Key Architectural Mechanisms |
| :--- | :--- | :--- |
| **Vanilla Transformer (2017)** | [`baselines/baseline_vanilla_tf.py`](baselines/baseline_vanilla_tf.py) | Post-LN, LayerNorm, Sinusoidal PE, ReLU, MHA |
| **GPT-2 Style (2019)** | [`baselines/baseline_gpt2.py`](baselines/baseline_gpt2.py) | Pre-LN, LayerNorm, Learned Pos Emb, GELU, MHA |
| **Llama-3 Style (2024)** | [`baselines/baseline_llama3.py`](baselines/baseline_llama3.py) | Pre-LN, RMSNorm, RoPE, GQA, SwiGLU |
| **Qwen3 / Gemma-3 Style (2025)** | [`baselines/baseline_modern_qknorm.py`](baselines/baseline_modern_qknorm.py) | Pre-LN, RMSNorm, QK-Norm, Alternating SWA/Global, RoPE, GQA, SwiGLU |

## Quick Start

```bash
# Install judge core + PyTorch CPU baselines (or run `nix develop` on NixOS)
pip install -r requirements-torch.txt

# 1. Plaintext diagnostic on a single problem (writes logs/dev_P04_report.json)
python3 leetarch.py dev --problem P04 --fast

# 2. Compliance & anti-cheat audit (isolated subprocess + Full-S_256 cipher)
python3 leetarch.py audit submissions/solution.py

# 3. Full blind evaluation (Standard 300s/problem; add --fast for 45s/problem)
python3 leetarch.py submit submissions/solution.py
```

## How to Submit Your Architecture

1. Fork this repository and create a branch.
2. Add your submission directory under `submissions/<your-id>/`:
   - `submissions/<your-id>/solution.py` implementing `Solution` (`fit`, `export_weights`, `load_weights`, `predict_packed`)
   - `submissions/<your-id>/meta.json` (see [`submissions/example_meta.json`](submissions/example_meta.json))
3. Pass `python3 leetarch.py audit submissions/<your-id>/solution.py` locally.
4. Open a Pull Request (do **not** modify `leetarch/`, `problems/`, `scripts/`, `judge_config.json`, `leaderboard/`, `docs/`, or `.github/workflows/`).
5. GitHub Actions automatically evaluates all 6 tasks in parallel on standardized `ubuntu-24.04` (4-vCPU) runners and posts a signed `scorecard.json` summary directly on your PR.
6. Upon merge, your CI-verified score is published to [`leaderboard/leaderboard.json`](leaderboard/leaderboard.json) and rendered on [https://jachinshen.github.io/LeetArch/](https://jachinshen.github.io/LeetArch/).

## Hard Limits (`judge_config.json`)

| Limit | Standard Value | Status |
| :--- | :--- | :---: |
| Exported parameters | `<= 1,000,000` scalars (`<= 4 MiB`) | `PLE` |
| Blind cipher / sandbox / dtype | Full-$S_{256}$ bijection, no `eval`/`re`/`json` in inference | `CLE` |
| Training CPU time per problem | `600s` (`Standard`) / `60s` (`Fast`), 4 threads | `TLE` |
| Inference CPU time per problem | `<= 120s` (4 threads, ~30s wall) | `TLE` |
| Peak process RSS | `<= 2,048 MiB` | `MLE` |

## License

MIT
