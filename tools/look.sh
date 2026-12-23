#!/bin/bash
# look.sh : capture the seven views and lay them out. a.jpg = hero | photo, b.jpg = ring lace cuff, c.jpg = orbit back thumb
rm -rf work/s; timeout 75 node tools/shot.mjs work/s hero=hero ring=ring lace=lace cuff=cuff orbit=orbit back=back thumb=thumb "$@" | grep -v powerPref | cut -c1-300 | head -n 12 | cut -c1-300 | head -n 12
[ -f work/s/thumb.png ] || { echo "no captures"; exit 1; }
python tools/sheet.py work/a.jpg 1350 work/s/hero.png work/hero1080.png &
python tools/sheet.py work/b.jpg 1100 work/s/ring.png work/s/lace.png work/s/cuff.png &
python tools/sheet.py work/c.jpg 1100 work/s/orbit.png work/s/back.png work/s/thumb.png & wait
