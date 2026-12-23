# skin seen through the holes (dark 15 %) and thread tops (light 8 %) in matching patches, linear light and hue ratios
import cv2, numpy as np
a = cv2.imread('work/s/hero.png'); b = cv2.imread('work/hero1080.png'); a = cv2.resize(a, (1080, 1350), interpolation=cv2.INTER_AREA)
lin = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055) ** 2.4)
P = dict(arm1=(190,1240),arm2=(240,1240),arm3=(290,1240),arm4=(340,1240),arm5=(390,1240),armlow=(300,1310),palmL=(410,800),palmM=(470,850),palmR=(590,770),heel=(540,900),pinkyMid=(600,480),ringMid=(650,370),midMid=(730,260),index=(880,280),thumb=(560,430),knuck=(790,650),ruffC=(390,1040),ruffR=(480,1080))
def st(im, x, y, r=20):
    p = lin(im[y-r:y+r, x-r:x+r].reshape(-1, 3)[:, ::-1] / 255.); Y = p @ [.2126,.7152,.0722]; o = np.argsort(Y); n = len(o)
    return p[o[:int(n*.15)]].mean(0), p[o[-int(n*.08):]].mean(0)
f = lambda c: f'{c[0]:.3f} 1:{c[1]/c[0]:.2f}:{c[2]/c[0]:.2f}'
print(f"{'':9s}{'skin render':18s}{'skin photo':18s}| {'thread render':18s}{'thread photo':18s}")
for k, (x, y) in P.items():
    s, t = st(a, x, y); u, v = st(b, x, y); print(f'{k:9s}{f(s):18s}{f(u):18s}| {f(t):18s}{f(v):18s}')
