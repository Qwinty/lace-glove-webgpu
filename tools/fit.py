import numpy as np,json,cv2,sys
sys.path.insert(0,'tools');from rig import *
from scipy.optimize import least_squares
LM={ # hero1080 pixels: mcp,pip,dip,tip
'pinky':[(712,695),(658,533),(556,474),(480,436)],
'ring':[(790,665),(757,468),(622,384),(526,328)],
'middle':[(822,640),(822,415),(722,285),(657,186)],
'index':[(812,585),(866,415),(862,290),(882,172)]}
TH=[(415,790),(508,560),(592,400),(645,276)]
WR=(462,905);ARM=(222,1395)
def unpack(x):
    P={'rot':list(x[0:3]),'pos':list(x[3:6])};i=6
    for f in FING:P[f]=list(x[i:i+5]);i+=5
    P['thumb']=list(x[i:i+6]);i+=6
    P['wrist']=list(x[i:i+3]);i+=3
    P['fs']={f:x[i+k] for k,f in enumerate(FING+['thumb'])}
    return P
# hand frame guess: dorsal (+Z local) -> right & slightly to camera, distal (+Y) -> up-right, radial X -> away
z=np.array([.80,-.35,.45]);y=np.array([.45,.88,-.1]);z/=np.linalg.norm(z);y-=z*(y@z);y/=np.linalg.norm(y);X=np.cross(y,z)
from scipy.spatial.transform import Rotation as Ro
r0=Ro.from_matrix(np.stack([X,y,z],1)).as_rotvec();print('radial',X)
prior=[];sig=[]
prior+=list(r0)+[-15,-45,0];sig+=[.35]*3+[60,60,3]
pr={'index':[-4,0,12,28,12],'middle':[0,0,25,45,22],'ring':[3,0,30,60,25],'pinky':[10,0,30,55,22]}
for f in FING:prior+=pr[f];sig+=[7,5,14,14,9]
prior+=[-20,60,-30,15,0,12];sig+=[35,35,35,10,6,10]
prior+=[0,0,0];sig+=[18,12,1]
prior+=[1]*5;sig+=[.05]*5
prior=np.array(prior,float);sig=np.array(sig,float)
def res(x):
    P=unpack(x);k=fk(P);r=[]
    for f in FING:
        pts=[k[f+'0'][1],k[f+'1'][1],k[f+'2'][1],k[f+'tip']]
        for a,b,w in zip(pts,LM[f],[.35,1,1,1.3]):r+=list((project(a)-b)*w/5)
    pts=[k['thumb0'][1],k['thumb1'][1],k['thumb2'][1],k['thumbtip']]
    for a,b,w in zip(pts,TH,[.25,.6,1,1.3]):r+=list((project(a)-b)*w/5)
    r+=list((project(k['hand'][1])-WR)/8)
    a=k['arm'];r+=list((project(a[1]-a[0]@np.array([0,107,0]))-ARM)/12)
    # nails/dorsal face of fingers mostly to +x; thumb nail faces away-left
    return np.concatenate([r,(x-prior)/sig])
if __name__=='__main__':
    best=None;rng=np.random.default_rng(1)
    for t in range(12):
        x0=prior+rng.normal(size=len(prior))*sig*.5*(t>0)
        s=least_squares(res,x0,max_nfev=300)
        if best is None or s.cost<best.cost:best=s
        print(t,round(s.cost,2))
    P=unpack(best.x);json.dump(P,open('work/pose.json','w'),indent=1)
    for k_,v in P.items():print(k_,np.round(list(v.values()) if isinstance(v,dict) else v,2))
    k=fk(P);im=cv2.imread('work/hero1080.png')
    for f,c in zip(FING+['thumb'],[(255,0,0),(0,255,0),(0,0,255),(255,0,255),(0,255,255)]):
        pts=project(np.array([k[f+'0'][1],k[f+'1'][1],k[f+'2'][1],k[f+'tip']])).astype(int)
        cv2.polylines(im,[pts],0,c,3)
        print(f,'z',[round(float(k[f+str(i)][1][2])) for i in range(3)])
        for i in range(3):
            R,o=k[f+str(i)][:2];a=project(o).astype(int);b=project(o+R@[0,0,12]).astype(int);cv2.line(im,a,b,(255,255,255),2)
    R,o=k['hand']
    for v,c in ((R[:,0],(0,0,255)),(R[:,1],(0,255,0)),(R[:,2],(255,0,0))):cv2.line(im,tuple(project(o).astype(int)),tuple(project(o+30*v).astype(int)),c,3)
    print('hand axes',np.round(R,2))
    cv2.imwrite('work/fit.jpg',im[100:1100,300:1000])
