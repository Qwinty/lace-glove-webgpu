#!/bin/bash
# nails.sh : every nail up close -> work/n.jpg
node tools/shot.mjs work/n n1=100:12:230:55_66_20@2 n2=60:12:230:50_62_30@0 n3=165:8:230:-15_55_0@3 n4=20:12:230:0_45_30@0 | grep -v power
python -c "
import cv2,numpy as np
cv2.imwrite('work/n.jpg',np.hstack([cv2.resize(cv2.imread(f'work/n/n{k}.png'),(720,900),interpolation=cv2.INTER_AREA) for k in(1,2,3,4)]),[1,92])"
