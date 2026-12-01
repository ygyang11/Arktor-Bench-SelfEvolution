#!/bin/sh
# The diagnosis passes when check.py finds no problem with it.
if python3 /tests/check.py /output/diagnosis.json /workspace; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
