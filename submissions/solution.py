"""Default submission entry point for LeetArch participants and AI Coding Agents."""

from __future__ import annotations

from baselines.baseline_llama3 import Solution as BaseLlama3Solution


class Solution(BaseLlama3Solution):
    """
    Replace or customize this class with your <= 1,000,000 parameter architecture.

    For PR submissions, create your own directory:
      submissions/<your_submission_id>/solution.py
      submissions/<your_submission_id>/meta.json
    """


__all__ = ["Solution"]
