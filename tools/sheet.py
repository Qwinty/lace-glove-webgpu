# sheet.py out.jpg height img[@x,y,w,h] ... : contact sheet
import cv2,sys,numpy as np
H=int(sys.argv[2]);r=[]
for a in sys.argv[3:]:
    p,_,c=a.partition('@');im=cv2.imread(p)
    if c:x,y,w,h=map(int,c.split(','));im=im[y:y+h,x:x+w]
    r.append(cv2.resize(im,(int(im.shape[1]*H/im.shape[0]),H),interpolation=cv2.INTER_AREA))
cv2.imwrite(sys.argv[1],np.hstack(r),[1,93])
