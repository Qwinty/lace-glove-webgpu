# Third-party material

No third-party models, textures, photos, HDRIs or fonts are used. Hand, glove, lace pattern, ruffle, ring, pearl, skin relief,
light and background are all made by the scripts in `tools/` and the shaders in `src/`. No pixels of `refs/` are in the scene;
the pictures were used only for measuring and comparing.

| What | Used for | Source | Licence |
|---|---|---|---|
| three.js 0.188 | rendering in the page | https://github.com/mrdoob/three.js | MIT |
| Vite | build and local server | https://github.com/vitejs/vite | MIT |
| Playwright | captures and frame-rate measurement, not part of the page | https://github.com/microsoft/playwright | Apache-2.0 |

Tools that produced data but are not shipped: Blender 5.2 (GPL, its output is free to use), Python with NumPy, SciPy, Numba, OpenCV, Matplotlib.

## Viewing references made with an image generator

A few pictures of bare hands, nails and lace were generated with an image generator (`work/genref/`) because the photos do not show them.
They were only looked at. No pixels of them are in the scene.
