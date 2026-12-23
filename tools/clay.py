# clay.py <h|-> views [npz] : build, render, contact sheet with the photo contour over the hero view
import subprocess, sys, os, cv2, numpy as np
B = os.environ.get('BLENDER', 'blender')
h, views = sys.argv[1:3]
npz = sys.argv[3] if len(sys.argv) > 3 else 'work/clay.npz'
if h != '-':
    subprocess.run([sys.executable, 'tools/build_clay.py', h], check=True)
cwd = os.getcwd()
r = subprocess.run([B, '-b', '--python-exit-code', '1', '--python', 'tools/clay_render.py', '--', npz, os.path.join(cwd, 'work', 'c'), views, '540'],
                   capture_output=True, text=True)
if r.returncode:
    print(r.stdout[-1500:], r.stderr[-1500:])
    sys.exit(1)
ims = []
for i, v in enumerate(views.split(',')):
    im = cv2.imread(f'work/c_{i}.png')
    if v == '0':
        m = cv2.resize(cv2.imread('work/mask.png', 0), (540, 675))
        cs, _ = cv2.findContours((m > 127).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(im, cs, -1, (0, 255, 255), 1)
    ims.append(im)
n = min(3, len(ims))
while len(ims) % n:
    ims.append(np.zeros_like(ims[0]))
cv2.imwrite('work/clay.jpg', np.vstack([np.hstack(ims[i:i + n]) for i in range(0, len(ims), n)]), [1, 92])
