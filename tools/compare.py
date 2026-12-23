# colour of matching patches: render vs photo (sRGB), hero view
import cv2, sys
a = cv2.imread(sys.argv[1] if len(sys.argv) > 1 else 'work/s/hero.png')
b = cv2.imread('work/hero1080.png')
m = lambda im, x, y, r=15: tuple(int(v) for v in im[y - r:y + r, x - r:x + r].reshape(-1, 3).mean(0)[::-1])
P = dict(armL=(170, 1300), armM=(270, 1300), armR=(380, 1300), palm=(450, 850), pinkyside=(690, 600), pinkytop=(655, 520), ringtop=(740, 430), midtop=(800, 340), indexR=(880, 300),
         thumbtip=(620, 330), thumbbase=(480, 560), dorsal=(790, 690), ruffle=(400, 1060), bgTL=(60, 60), bgT=(560, 60), bgR=(1040, 340), bgL=(40, 700), bgBR=(1040, 1300), bgR2=(960, 900), bgB=(700, 1300))
for k, (x, y) in P.items():
    u, v = m(a, x, y), m(b, x, y)
    print(f'{k:10s} render {str(u):16s} photo {str(v):16s} diff {tuple(i - j for i, j in zip(u, v))}')
