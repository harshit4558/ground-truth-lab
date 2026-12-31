"""Entry point for the official scorer: --adapter cw_own_adapter:OwnModelAdapter (PYTHONPATH=src:scripts)."""

from gt.cw.score import official_adapter

OwnModelAdapter = official_adapter()
