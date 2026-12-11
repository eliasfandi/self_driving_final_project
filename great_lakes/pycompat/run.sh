#!/bin/bash
# Puts sitecustomize.py and the stub modules on the path before anything else loads.
export PYTHONPATH="/opt/great_lakes/pycompat${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
