#!/bin/bash
# bakekeys.sh first last step samples ; fails loudly
BL="${BLENDER:-blender}"
"$BL" -b --factory-startup --python-exit-code 1 --python tools/bake.py -- $1 $2 $3 $4 > work/bake_$1.log 2>&1; rc=$?
grep KEY work/bake_$1.log | tail -n 1
[ $rc = 0 ] || { echo "BAKE $1 FAILED"; grep -v "^$" work/bake_$1.log | tail -n 5; }
exit $rc
