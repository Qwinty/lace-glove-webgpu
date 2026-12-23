#!/bin/bash
# light for the whole loop: every second key, one job (two at once fight over the GPU memory)
rm -f work/bake/k*.npz
tools/bakekeys.sh 0 24 2 ${1:-96}; rc=$?
n=$(ls work/bake | wc -l); echo "keys baked: $n of 12"
[ $rc = 0 ] && [ $n = 12 ]
