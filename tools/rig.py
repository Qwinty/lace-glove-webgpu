"""Hand skeleton: left hand, mm. Local axes: +X radial (thumb side), +Y distal, +Z dorsal. World: camera space of the hero
view (x right, y up, z towards the viewer)."""
import numpy as np, json, os
FING=['index','middle','ring','pinky']
MCP={'index':[24.5,83,1.5],'middle':[4,87,4],'ring':[-15,81,2.5],'pinky':[-31.5,71.5,-2.5]}
LEN={'index':[41,24,24],'middle':[45,28,25.5],'ring':[42,27,25.5],'pinky':[33.5,20,22.5]}
CMC=np.array([19.,17,-11]); TLEN=[45,33,29.5]
def rx(a):c,s=np.cos(a),np.sin(a);return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def ry(a):c,s=np.cos(a),np.sin(a);return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rz(a):c,s=np.cos(a),np.sin(a);return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def rotvec(v):
    v=np.asarray(v,float);t=np.linalg.norm(v)
    if t<1e-9:return np.eye(3)
    k=v/t;K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+np.sin(t)*K+(1-np.cos(t))*K@K
# pose dict (degrees): fingers {f:[abd, roll, mcp, pip, dip]}, thumb {mc:[3 rotvec deg], mcp, mcp_abd, ip}, wrist [flex, dev, twist], root rotvec+pos, scale
def fk(P):
    d=np.pi/180;S=P.get('fs',{})
    Rh=rotvec(np.array(P['rot'])) ; T=np.array(P['pos'],float)
    out={}
    out['hand']=(Rh,T)
    w=P.get('wrist',[0,0,0])
    # forearm hangs from the wrist; angles describe forearm relative to the hand
    Ra=Rh@rz(w[1]*d)@rx(w[0]*d)@ry(w[2]*d)
    out['arm']=(Ra,T)
    for f in FING:
        ab,ro,m,p,q=[a*d for a in P[f]]
        L=np.array(LEN[f])*S.get(f,1)
        tw=P.get('twist',{}).get(f,0)*d           # the end of a finger turns a little about its own axis
        R=Rh@rz(ab)@ry(ro)@rx(-m);o=Rh@np.array(MCP[f],float)+T
        out[f+'0']=(R,o,L[0]); o=o+R@[0,L[0],0]; R=R@rx(-p)@ry(.4*tw)
        out[f+'1']=(R,o,L[1]); o=o+R@[0,L[1],0]; R=R@rx(-q)@ry(.6*tw)
        out[f+'2']=(R,o,L[2]); out[f+'tip']=o+R@[0,L[2],0]
    t=P['thumb'];L=np.array(TLEN)*S.get('thumb',1)
    R=Rh@rz(-t[0]*d)@rx(-t[1]*d)@ry(t[2]*d);o=Rh@CMC+T   # radial spread, palmar lift, roll
    out['thumb0']=(R,o,L[0]);o=o+R@[0,L[0],0];R=R@rz(t[4]*d)@rx(-t[3]*d)
    out['thumb1']=(R,o,L[1]);o=o+R@[0,L[1],0];R=R@rx(-t[5]*d)
    out['thumb2']=(R,o,L[2]);out['thumbtip']=o+R@[0,L[2],0]
    return out
# hero camera
FOV=20.0;W,H=1080,1350;DIST=H/2/5.1/np.tan(FOV/2*np.pi/180)
def project(p):
    p=np.asarray(p,float);f=H/2/np.tan(FOV/2*np.pi/180);z=DIST-p[...,2]
    return np.stack([W/2+f*p[...,0]/z,H/2-f*p[...,1]/z],-1)
def load():return json.load(open(os.path.join(os.path.dirname(__file__),'../work/pose.json')))
