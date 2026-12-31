#!/bin/sh
# Tests of the ContextWorld model code, in its own environment. The files run side by side.
cd "$(dirname "$0")/.." || exit 1
export PYTHONPATH=src:scripts:runs/contextworld/repo
pids=""
for f in model pipeline score rehearsal; do
  runs/contextworld/cwenv/bin/python -m pytest "tests/cw/test_$f.py" --tb=short -W ignore & pids="$pids $!"
done
bad=0
for p in $pids; do wait "$p" || bad=1; done
exit $bad
