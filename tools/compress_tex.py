"""Convert public/tex/*.png to bit-exact lossless WebP and archive PNGs to work/tex-png/."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import time
import numpy as np
from PIL import Image

TEX_DIR = Path('public/tex')
BACKUP_DIR = Path('work/tex-png')
NAMES = ['band', 'dorsal', 'palmar', 'ruffle', 'skin']


def convert_one(name: str) -> tuple[str, int, int, float]:
    t0 = time.perf_counter()
    png_src = TEX_DIR / f'{name}.png'
    png_bak = BACKUP_DIR / f'{name}.png'
    if not png_src.exists() and png_bak.exists():
        src = png_bak
    elif png_src.exists():
        src = png_src
    else:
        raise FileNotFoundError(f'Missing {png_src} and {png_bak}')

    im = Image.open(src)
    orig = np.array(im)
    out = TEX_DIR / f'{name}.webp'
    im.save(out, format='WEBP', lossless=True, exact=True, method=6, quality=100)

    decoded = np.array(Image.open(out))
    if orig.shape != decoded.shape or not np.array_equal(orig, decoded):
        out.unlink(missing_ok=True)
        raise RuntimeError(f'Lossless verification failed for {name}')

    raw_bytes = src.stat().st_size
    webp_bytes = out.stat().st_size

    if png_src.exists():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        shutil.move(str(png_src), str(png_bak))

    return name, raw_bytes, webp_bytes, time.perf_counter() - t0


def main() -> None:
    with ThreadPoolExecutor(max_workers=len(NAMES)) as pool:
        results = list(pool.map(convert_one, NAMES))

    tot_png = sum(r[1] for r in results)
    tot_webp = sum(r[2] for r in results)
    for name, png_b, webp_b, dt in results:
        pct = (1.0 - webp_b / png_b) * 100.0
        print(f'{name:8s}  PNG {png_b/1e6:6.2f} MB -> WebP {webp_b/1e6:6.2f} MB  (-{pct:4.1f}%, exact, {dt:.1f}s)')
    pct_tot = (1.0 - tot_webp / tot_png) * 100.0
    print(f'TOTAL     PNG {tot_png/1e6:6.2f} MB -> WebP {tot_webp/1e6:6.2f} MB  (-{(tot_png-tot_webp)/1e6:.2f} MB / -{pct_tot:.1f}%)')


if __name__ == '__main__':
    main()
