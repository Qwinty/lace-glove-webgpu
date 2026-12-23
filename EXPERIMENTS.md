# Experiments

`best` is a git tag. A round starts from `best`; a round that loses the blind A/B against `best`, or drops an axis without a gain
elsewhere, is dropped with `git checkout best -- src tools work/pose.json` and a rebuild (`bash work/full.sh`, about 5 minutes).
Scores: Hand / Skin / Lace / Ring / Light / Motion / Any angle. Two critics looking at the same pictures differ by about half a point,
so the A/B decides, not half a point.

| Round | Base | Goal | Changed | Measured | A/B vs best | Score | Decision |
|---|---|---|---|---|---|---|---|
| 11-16 | R10 | lace, skin | lace redrawn, relief formula, net, gathers, nails | - | - | 6.5 each | kept (no git yet) |
| 17 | R16 | fog | fog removed | - | - | 7.5/7/7/7/8/7.5/6 = 6 | kept |
| 18-22 | prev. | cloth, seams | cloth solver, woven petals and net pitch from macro | row pitch, net pitch in mm | - | 6-6.5 | kept |
| 23-26 | prev. | thread look | cord() and weave() from macro, thread gaps fixed | - | - | 6.5 | kept |
| 27 | R26 | palm colour, petals | closed milky petals, net closer to the skin | palm RGB 170/124/116 | - | 7.5/7.5/7.5/7.5/8/8/7 = 7 | kept |
| 28-29 | prev. | flower motif, nails | open heart in a ring of pads; geometric knuckles | - | - | 6.5, 6.5 | kept, should have been dropped |
| 30 | R29 | petals, folds | petals of separate rows with gaps, net rolls as geometry | - | - | 7.5/7.5/7/7.5/8/8/7 = 7 | **best** (tag r30) |
| 31 | R30 | hand under the glove, thread look | bare hand rebuilt (tips, nails, creases), tendons that move, rows at the pitch of the photo, sheer petals from afar | row pitch 0.45 of a net cell | not done | 7/7/7.5/7/8/7.5/6.5 = 6.5 | see R32 |
| 32 | R31 | ends of the fingers | nail plates bend with the tip, ring and little nails face the camera, petals along the finger seams, outlines kept in the mips, hood of crumpled net, pearl | tips: `work/tone.py` | lost to R30, 2:13 (80 %) | 7/7/7/7.5/8/7.5/6.5 = 6.5 | tips and nails back to R30 slimness, loose petals removed |
| 33 | R32 | fingers, seams, little-finger root | slim tips and glossy nails of R30, scalloped half flowers + cord with leaves along the seams, seam drawn last with a soft height mask, palm seam straight down as in the photo, folds only left of it, one flower drawn across both pieces, rosier lit skin | `work/tone.py`: ring nail, pinky under, pinky joint within 10 | **won against R30, 17:0 (85 %)** | 7.5/7/7/7.5/8/8/6.5 = 6.5 | new `best` |
| 34 | R33 | lace motif near, outline of the glove, pearl | cloth rows at 0.31 mm and fuller, even smooth outline yarn, closed pads without outline, stems start at the rim, thinner tulle, 30 000 loose fibres as geometry, creamier pearl with crisp lights, warmer rougher gold, near skin lighter | `work/patch.py` (4 s bench beside the macro photo), `work/tn.py` | **won against R33, 17:0 (78 %)** | 7.5/7.5/7/7.5/8/8/7 = 7 | new `best`; next: petals less alike |
| 35 | R34 | shadow of the ring, folds that move, calmer fingers | directional ring shadow, folds tied to the joints, fewer finger motifs, tone of the palm | `work/tone.py`, fold range per loop | won against R34, 12:4 (80 %) | 7.5/7/6.5/7.5/8/7.5/6.5 = 6.5 | new `best` |
| 36 | R35 | embroidery close up | weave with cross ties, low woolly outline, cloth (.47-.60) and cord (from .84) told apart by height | `work/patch.py` | won against R35 (64 %) | 7.5/7.5/7/7.5/8/8/7 = 7 | new `best` |
| 37 | R36 | pattern falls apart, seams too wide | `join` ties every loose thread, seams half as wide, one shadow for skin and thread, stout claws | 3x crops beside the photo, `work/cordtone.py` | **won against R36, 16:0 (88 %)** | 7.5/7.5/7/8/8/8/7 = 7 | new `best`, the largest step |
| 38 | R37 | ruffle, webs, outlines | whole flowers on the ruffle, two-lobed pearl, finer outlines, plain net in the webs, softer finger bends | `work/big.py` | lost to R37 (72 %): motifs cut at the webs | 7.5/7.5/7/7.5/8/8/6.5 = 6.5 | glove rolled back, ruffle and pearl kept; delivered as tag `final`, not scored |

## Settled by measurement, do not turn again

| Knob | Value | Why |
|---|---|---|
| net pitch | 0.80 mm back, 0.85 mm palm | cell width in refs/05 and 06 against the knuckle |
| row pitch in petals | 0.87 x 0.41 = 0.36 mm (R36; 0.31 in R34) | 14-16 rows in a petal of refs/06, seen side by side on the bench; the older reading of 0.45 of a net cell was wrong; 1.32 read as ruled hatching (R30), closed felt read as cream (R26) |
| outline of a petal | about 0.4 mm | half a net cell in refs/06 |
| outline height in the texture | at least 0.84 | below that the outline vanishes in the mips and the flower becomes a white blob (R31) |
| tip twist | index -18, middle -12, ring -26, little -28 | index -52 looked displaced from behind (Maxim); at -5 the nails of ring and little finger are hidden in the hero, the photo shows them |
| nails, free edge | bends down 0.034 mm per mm2 | at 0.012 the plate stood off like a claw and cut the end of the glove flat |
| render scale while measuring | 1.28 fixed | the page lowers it only on slow machines; `tools/fps.mjs` locks it |
