#!/bin/bash
# quick.sh [lace names...] : redraw the lace, rebuild the cuff, bake one key, pack, capture
(python tools/ruffle.py | tail -n 3; python tools/cuff.py | tail -n 1) & for n in "$@"; do python tools/lace.py $n 2>&1 | tail -n 2 & done; wait
rm -f work/bake/k*.npz; tools/bakekeys.sh 0 1 1 48 | tail -n 2 && python tools/pack.py | tail -n 1 && tools/look.sh
