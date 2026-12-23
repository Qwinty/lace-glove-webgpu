# silhouette of the subject in the hero photo (measurement only)
import cv2,numpy as np
im=cv2.imread('work/hero1080.png');lab=cv2.cvtColor(im.astype(np.float32)/255,cv2.COLOR_BGR2Lab)
gc=np.full(im.shape[:2],cv2.GC_PR_BGD,np.uint8)
H,W=gc.shape
# polynomial background fit
yy,xx=np.mgrid[0:H,0:W];x=xx/W*2-1;y=yy/H*2-1
A=np.stack([x**i*y**j for i in range(5) for j in range(5-i)],-1)
m=np.ones((H,W),bool);m[150:1350,20:920]=False
m[:640,:430]=True;m[1050:,620:]=True;m[:200,:600]=True;m[800:,680:]=True;m[900:,:150]=True
c,*_=np.linalg.lstsq(A[m][::7],lab[m][::7],rcond=None);bg=A@c
np.save('work/bgpoly.npy',c)
d=np.sqrt((((lab-bg)*[.8,1.6,1.3])**2).sum(-1));d=cv2.GaussianBlur(d,(0,0),2)
gc[d>7]=cv2.GC_PR_FGD;gc[m]=cv2.GC_BGD
b=np.zeros((1,65));f=np.zeros((1,65))
cv2.grabCut(im,gc,None,b,f,6,cv2.GC_INIT_WITH_MASK)
k=((gc==1)|(gc==3)).astype(np.uint8)
k=cv2.morphologyEx(k,cv2.MORPH_OPEN,np.ones((5,5)))
n,l,s,_=cv2.connectedComponentsWithStats(k);k=(l==1+np.argmax(s[1:,4])).astype(np.uint8)
cv2.imwrite('work/mask.png',k*255)
o=im.copy();cs,_=cv2.findContours(k,cv2.RETR_CCOMP,cv2.CHAIN_APPROX_NONE);cv2.drawContours(o,cs,-1,(0,0,255),2);cv2.imwrite('work/mask.jpg',o)
bgi=cv2.cvtColor(bg.astype(np.float32),cv2.COLOR_Lab2BGR);print('bg residual',np.abs(im/255.-bgi)[m].mean())
