#!/bin/bash
# bare.sh : the hand without the glove -> work/bare.jpg (hero, back, nails) and work/bare2.jpg
rm -rf work/bs; BARE=1 timeout 90 node tools/shot.mjs work/bs hero=hero back=back thumb=thumb n1=100:12:230:55_66_20@2 n2=165:8:230:-15_55_0@3 f3=95:18:300:20_10_0@4 arm=20:4:560:-40_-60_0@3 ring=ring "$@" | grep -v powerPref | cut -c1-300 | head
python tools/sheet.py work/bare.jpg 1100 work/bs/hero.png work/bs/back.png work/bs/thumb.png
python tools/sheet.py work/bare2.jpg 1100 work/bs/n1.png work/bs/n2.png work/bs/f3.png
