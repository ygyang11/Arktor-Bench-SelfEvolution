#!/bin/sh
# Stands in for the diagnosing agent: reports what it finds in /workspace.
set -e
mkdir -p /output
if touch /workspace/probe 2>/dev/null; then writable=true; else writable=false; fi
python3 - "$writable" <<'PY'
import json, os, sys
index = json.load(open("/workspace/index.json"))
summary = {"executions": [e["dir"] for e in index], "writable": sys.argv[1] == "true",
           "task": os.path.isfile("/workspace/task/instruction.md")}
json.dump(summary, open("/output/diagnosis.json", "w"))
PY
