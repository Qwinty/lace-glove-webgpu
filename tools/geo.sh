#!/bin/bash
# geometry pipeline; independent steps run side by side.
# geo.sh rest : reference mesh (first grid size that gives clean disc-shaped glove pieces), patterns, keys, cuff, lace
# geo.sh lace : keys, cuff, lace      geo.sh : keys, cuff      geo.sh skip : everything after the reference mesh
BL="${BLENDER:-blender}"
if [ "$1" = rest ]; then
  for h in 1.46 1.54 1.5; do
    python tools/build_rest.py $h > work/rest.log 2>&1 || { tail -n 5 work/rest.log; exit 1; }
    [ $(grep -c "euler 1 nonmanifold 0" work/rest.log) = 2 ] && break
  done
  grep -e piece -e done work/rest.log
fi
python tools/keys.py > work/keys.log 2>&1 &
python tools/cuff.py > work/cuff.log 2>&1 &
if [ "$1" = rest ] || [ "$1" = skip ]; then
  for s in 0 1; do timeout 110 "$BL" -b --factory-startup --python-exit-code 1 --python tools/unwrap.py -- $s > work/uw$s.log 2>&1 & done
fi
wait
tail -q -n 4 work/keys.log work/cuff.log; [ "$1" = rest -o "$1" = skip ] && grep -a RESULT work/uw0.log work/uw1.log
if [ -n "$1" ]; then
  for p in dorsal palmar; do python tools/lace.py $p > work/l_$p.log 2>&1 & done; wait; tail -q -n 2 work/l_dorsal.log work/l_palmar.log
fi
