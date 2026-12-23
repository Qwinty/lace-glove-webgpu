# What exists today (checked 2026-12-22)

Pointers, not a recipe. Check current docs and source before relying on an API: much of this is newer than your training
data.

## On this machine

- three.js on npm is 0.188.0. Node 26, Python 3.14 and ffmpeg 9 are installed. Playwright Chromium is used for headless captures and benchmarks.
- **Two GPUs: the browser takes the integrated AMD by default**, and `powerPreference` is ignored on Windows. To get the
  RTX 3060, start Chromium with `--enable-unsafe-webgpu --force_high_performance_gpu` (plus `--headless=new` for captures).
  Without `--no-sandbox` the Playwright build was unstable here; use it only for your own local page.
- Check `adapter.info` in every capture and benchmark session: it must say `nvidia`, not `amd`.

## In three.js for WebGPU

Materials and shaders are written as nodes (TSL). Present in the repo, each with an official example at
https://threejs.org/examples/ (search "webgpu"):

- Materials: `MeshPhysicalNodeMaterial`, `MeshSSSNodeMaterial` (`webgpu_materials_sss`), sheen, transmission, alpha hash.
- Screen space and temporal: `SSGINode`, `GTAONode`, `SSRNode`, `SSSNode` (screen-space shadows), `TRAANode`, `TAAUNode`,
  `DenoiseNode`, `RecurrentDenoiseNode`, `DepthOfFieldNode`.
- Shadows and simulation: `webgpu_shadowmap_opacity`, `webgpu_shadow_contact`, `webgpu_compute_cloth`, `webgpu_skinning`.

## Path tracing in the browser

- https://github.com/gkjohnson/three-gpu-pathtracer: 0.0.31 has a WebGPU path tracer (`three-gpu-pathtracer/webgpu`); it
  is young and refines progressively. three.js also has a `webgpu_renderer_pathtracer` example.
- Browsers have no hardware ray tracing in WebGPU; everything runs in compute.

## Worth researching

- Real-time skin: subsurface scattering, the two specular lobes, how thin parts such as fingertips glow against light.
- Hand anatomy for artists: proportions, joint arcs, how fingers fan and curl together, tendons and knuckles.
- Lace and tulle in real time: when threads need geometry and when a texture is enough, and how to keep a fine mesh from
  shimmering and producing moiré at a distance.
- Pearl: why it looks lit from within (nacre, soft reflections, faint interference colour).
- Photographic light: a large soft window, a gentle rim, real exposure and tone mapping.

## General advice

- Silhouette and pose first. No material saves a bad hand.
- Compare at the same crop and size as the photo, and look at values and colour in numbers, not only by eye.
- Thin, bright, high-contrast fabric is where aliasing shows. Judge it in motion, not only in stills.
- Imperfection sells it: slight asymmetry, uneven tension in the fabric, variation in skin colour.
