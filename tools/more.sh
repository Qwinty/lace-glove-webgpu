#!/bin/bash
# more.sh : the free angles and nails of a critic round from the dev server -> work/d.jpg (nails), work/e.jpg (free angles)
rm -rf work/m; timeout 80 node tools/shot.mjs work/m n1=100:12:230:55_66_20@2 n2=165:8:230:-15_55_0@3 f1=60:12:700@2.2 f3=95:18:300:20_10_0@4 f4=-25:-14:260:-20_30_30@8 f5=200:10:520:0_0_0@3 | grep -v powerPref | cut -c1-300 | head -n 12
python tools/sheet.py work/d.jpg 1100 work/m/n1.png work/m/n2.png work/m/f3.png
python tools/sheet.py work/e.jpg 1100 work/m/f1.png work/m/f4.png work/m/f5.png
