#!/bin/bash
# peek.sh name=view@t ... : a few captures side by side in work/n.jpg
rm -rf work/n; node tools/shot.mjs work/n "$@" | grep -v -e power -e nvidia
python - "$@" <<'P'
import cv2,numpy as np,sys
cv2.imwrite('work/n.jpg',np.hstack([cv2.resize(cv2.imread(f"work/n/{a.split('=')[0]}.png"),(800,1000),interpolation=cv2.INTER_AREA) for a in sys.argv[1:]]),[1,92])
P
