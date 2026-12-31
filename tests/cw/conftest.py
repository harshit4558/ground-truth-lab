"""These tests need PyTorch: run them with scripts/test_cw.sh. Other environments skip them."""

from importlib.util import find_spec

collect_ignore_glob = [] if find_spec("torch") else ["test_*.py"]
