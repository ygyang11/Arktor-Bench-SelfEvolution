#!/bin/sh
# A diagnosis passes when it is a JSON file.
if python3 -c 'import json; json.load(open("/output/diagnosis.json"))'; then
    echo 1 > /logs/verifier/reward.txt
else
    echo 0 > /logs/verifier/reward.txt
fi
