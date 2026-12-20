---
name: leetarch-maintainer
description: >-
  Design, copywriting, baseline, and CI standards for maintaining the LeetArch
  repository and its GitHub Pages site (docs/index.html). Activate whenever
  editing docs/, README.md, AGENT.md, CONTRIBUTING.md, baselines/, or workflows.
---

# LeetArch Maintainer Skill

Follow these non-negotiable preferences when maintaining `JachinShen/LeetArch`.

## 1. Visual Design (Swiss International Typographic Style — Zero AI Slop)

- **Style**: Strict Swiss Design — asymmetric 2-column grid (left index rail `01–05` + right content column), zero `border-radius`, zero `box-shadow`, zero glassmorphism, zero purple/indigo gradients, zero SaaS hero banners/KPI card strips/pill badges.
- **Palette**: Pure `#ffffff` background, `#000000` ink, neutral grays (`#666`, `#d9d9d9`, `#f7f7f7`), and a single Swiss Red (`#e10600`) accent for Pareto frontier, active state, and `#1` rank.
- **Tables vs. Charts**:
  - Never allow horizontal scrolling on desktop tables.
  - Keep the **Leaderboard table minimal (`#`, `Model`, `Total Score` with inline Swiss horizontal bar only — no `Params`, `CPU`, or `Status` columns)**.
  - Move all secondary metrics (`Max Params`, `Total CPU`, `P01–P06` breakdown) into clean SVG visualizations (`03 / Visualizations`).
- **Chart Hygiene**:
  - Fit X-axis bounds tightly to actual data with rounded ticks (do not force `minX = 0` when models cluster in a narrow band).
  - Draw a solid stepped Pareto frontier curve extended to the right plot edge.
  - Use collision-aware label placement and group identical `(x, y)` coordinates so tied models share frontier status and tooltips.
  - Dynamically explain why gray (dominated) points are dominated using actual leaderboard entries.

## 2. Copywriting & Public Information Policy

- **Tone**: Direct, factual, restrained. Keep the background overview unified into a single concise paragraph. No marketing hype, no "pain-point" storytelling, no filler adjectives.
- **Bilingual**: Keep `中文` and `EN` strictly in sync across `docs/index.html`.
- **No whitepaper** on the public site or in the public repository (`leetarch_whitepaper.md` stays local and gitignored).
- **Never expose anti-cheat internals** (cipher/permutation, sandbox hooks, perturbation checks, `CLE` mechanics) in `docs/index.html`, `README.md`, `CONTRIBUTING.md`, `AGENT.md`, or PR comment templates. Keep enforcement strictly inside `leetarch/`.
- **Task descriptions**: Always show one concrete `Input → Output` example per task (`P01–P06`).
- **Participation section (`05`)**: Keep the on-page copyable Agent prompt to **one single sentence** pointing to raw `AGENT.md`; put all detailed procedures in `AGENT.md` and `CONTRIBUTING.md`.

## 3. Benchmarks, Baselines & CI Integrity

- **Baseline lineage**: Only include architectures proven at large production scale (Transformer lineage: 2017 Vanilla, 2019 GPT-2, 2024 Llama-3, 2025 Qwen3/Gemma-3). Do **not** add toy untrained baselines or SSM baselines unless explicitly requested.
- **Standardized CI**: Official leaderboard entries must be CI-verified on pinned `ubuntu-24.04` (4-vCPU, `OMP_NUM_THREADS=4`, 600s CPU Standard training budget per task, 6-way parallel matrix).
- **Protected paths on PRs**: `leetarch/`, `problems/`, `scripts/`, `judge_config.json`, `leaderboard/`, `docs/`, `.agents/`, `.github/workflows/`.
