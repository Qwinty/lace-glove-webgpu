# Lace glove: a photoreal hand, live in the browser

## Role

You are a senior real-time 3D artist and graphics programmer. You model, shade, light and animate, and you judge your
own renders the way a jewellery photographer would.

## Goal

Rebuild the photo `refs/01-hero.jpg` as a live 3D scene in the browser: a woman's left hand in a sheer white floral
lace glove with a ruffled cuff, wearing a baroque pearl ring in a gold setting, floating in soft window light. At the
hero camera, a screenshot of your scene placed next to the photo should be mistaken for another photo from the same
shoot. Then the hand moves, the viewer orbits the camera, and it still looks real.

The hand must be beautiful: feminine, slender, elegant, alive. A technically correct but ugly hand is a failure.

The same prompt is being run by another model, to compare the two in a post by Maxim. Work only in the current folder.
Its name is your letter, `<L>` below.

## What to deliver as the demo

- A web page built on **three.js with `WebGPURenderer`**. You choose everything else: materials, shading model, lighting,
  post-processing, raster or path tracing or both.
- **Opens on the hero shot**: same pose, framing, lens feel, light and background as `refs/01-hero.jpg`.
- **Animation**: a calm, realistic, seamless loop of 8–12 s that starts from the hero pose. Living movement with
  anatomically possible joints: fingers, wrist, and the lace and ruffle responding. The glove deforms with the hand; the
  ring stays seated on its finger.
- **Camera**: the viewer can orbit and zoom by mouse and touch, smoothly and within sensible limits, from the whole hand
  down to a close-up of the lace threads and the pearl. Every angle they can reach must hold up.
- **Performance**: at least 60 fps while moving, in a 1080×1350 viewport on this machine's NVIDIA RTX 3060 Laptop (6 GB).
  Internal resolution scaling is allowed. The picture may refine further when everything is still, but what is seen in
  motion is judged too.
- No interface on the picture except, if you want, one small hint that the camera can be moved. A short loading state is
  fine.
- **Test hooks**, so that you, the critic and Maxim see identical frames: URL parameters `?t=<seconds>` (freeze the
  animation at that time) and `?view=hero|orbit|back|thumb|ring|lace|cuff` (cameras matching `refs/01` to `refs/07`).

## Hard rules

1. **Model it yourself.** The hand, glove, ruffle and ring geometry is made by you, from scratch, in code or in the
   tools below. Not allowed: downloaded or bundled hand, body, glove or jewellery meshes; base meshes and parametric
   body or hand models (MakeHuman, MANO, SMPL and the like); image-to-3D or text-to-3D generators; Gaussian splats or
   photogrammetry.
2. **The photos are for looking, not for pasting.** No pixels of `refs/` in the scene: no projection, no billboard, no
   texture cut from them. Measuring and comparing against them is encouraged.
3. The lace pattern is your own work: geometry, a procedural pattern or a texture you generate by code.
4. Generic third-party material is allowed only if it is free to use and not a hand, glove or ring: HDRIs, tiling
   surface detail, code libraries. List each with its source and licence in `assets.md`.
5. Everything is served locally: nothing loads from a CDN at run time.

## Modelling tools: your choice

Use one, several or none of them; pure code in three.js is also fine. Say in `run-notes.md` what you chose and why.

- **Baku**: https://github.com/anomalyco/baku, a headless Blender for agents. Not installed.
- **Sculta**: https://github.com/wrong-nebula/sculta, a small modelling engine for agents. Runs with `npx -y sculta-3d`.
- **Blender**: Blender 5.2 LTS (or 4.5 LTS), run headless with `-b --python`.

If you install something, follow its official instructions and keep project files in this folder. 

**The other run works on this machine at the same time.** Use your own ports, browser profiles and session names. Stop
only processes you started, by PID, never by name (`taskkill /IM chrome.exe` would kill the other run's browser). The GPU
and its 6 GB of memory are shared: close browsers and Blender when you are not using them. Measure the frame rate when
`nvidia-smi` shows the GPU is otherwise idle; if it is busy, wait and measure again. Report the measurement together with
the GPU load before it.

## References

Read `refs/README.md` first: it says what to take from each picture and where the pictures disagree. The hero photo wins
every conflict.

`TECH.md` is a short list of what exists today and what is worth looking up. It is a starting point, not a plan.
Researching the best current approach is part of the job.

## Working method

Work autonomously to the end; don't stop for approval. Plan, build and revise in the order you think best. Look at your
own renders often, at full size, next to the photo. If an approach has stopped improving, replace it instead of tuning
it.

## Gauntlet: a critic subagent, pass at 9 of 10

You don't decide when it is good. A critic does.

1. **The critic** is a fresh subagent for every round: your own model at high effort, read-only, with no memory of your
   work. Give it `refs/`, `refs/README.md`, this section, the captures, and the previous round's defect list. Don't give
   it your code, your explanations or your own opinion of the result.
2. **Captures for each round**, taken in a real browser with WebGPU from the page as a viewer gets it, after the scene
   has finished loading, 1080×1350:
   - the seven `view` cameras at `t=0`;
   - at least four more angles that the viewer can reach and that you did not tune for;
   - eight frames spread over the loop, plus a short run of consecutive frames of the fastest movement;
   - the hero capture side by side with `refs/01-hero.jpg` at the same size;
   - the measured frame rate while the camera and hand are moving.
3. **Scores.** The critic scores 1–10 on each axis, with evidence it can point to in a named capture:

   | Axis | The question |
   |---|---|
   | Hand | Is it a real, beautiful woman's hand: proportions, joints, nails, gesture, silhouette? |
   | Skin | Does it read as living skin through the lace and on the bare forearm? |
   | Lace glove | Is it thin fabric made of threads, stretched over a hand, with a real ruffle? |
   | Ring | Do the pearl and the gold look like a pearl and gold, and does the ring sit on the finger? |
   | Light and picture | Does the hero view match the photo's light, colour, depth and framing? |
   | Motion | Does the hand move like a living one, with fabric and ring following, and no visible loop seam? |
   | Any angle | Does it hold up from the free angles and in close-up? |

   Scale: 5 is a good game asset. 7 is good CG that anyone still recognises as CG. 9 means a careful viewer takes the
   capture for a photo and the critic can name only details. 10 is indistinguishable from the photo. The critic also
   lists every defect in order of how much it hurts, and names the one thing that most gives away that this is CG.
4. **The score of a round is its lowest axis. Pass: every axis at 9 or higher**, and at least 60 fps.
5. Below that, fix the most damaging defects first, then run the next round with a new critic. Don't argue with the
   critic, coach it, lower the bar or drop captures that look bad.
6. If the lowest axis hasn't risen for two rounds, change the approach for that axis.
7. After 10 rounds without a pass, stop, deliver the best version, and say plainly which axes did not reach 9 and why.
   An honest 7 is worth more than an invented 9.

Keep `review.md`: for each round, the critic's scores and defects word for word, what you changed, and the paths of the
captures in `out/rounds/<n>/`.

## Deliver

In this folder:
- the source, and a production build in `dist/`; `README.md` with one command to install and one to start it;
- `out/lace-glove.mp4`: 1080×1350, 30 fps, 12–20 s, no text, recorded from the real page: the hero shot with the hand
  moving, a camera orbit, a close-up of ring and lace, and back to the hero;
- `out/stills/`: the seven views;
- `review.md`, `assets.md`, and `run-notes.md` with model id, effort, start and end time, number of critic rounds, token
  use and cost if you can see them, tools chosen, frame rate, and what was hard.

Leave everything in this folder; it is collected from here. Don't put the model's name into the video, the stills or the
page: Maxim watches blind first.

Don't publish, post, deploy or change any account. Don't read the other run's folder or `..\kit`.

Finish with a short summary: the critic's final scores, the weakest point, how to start the demo, and the path to the video.
