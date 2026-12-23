// Cameras: orbit angles in degrees around a point in millimetres. Vertical field of view is 20 degrees everywhere.
export const VIEWS = {
  hero: { az: 0, el: 0, d: 750.7, at: [0, 0, 0] },
  orbit: { az: -13, el: 0, d: 750.7, at: [0, 0, 0] },
  back: { az: 106, el: 2, d: 740, at: [0, 0, 0] },
  thumb: { az: 165, el: 2, d: 740, at: [0, 0, 0] },
  ring: { az: 12, el: 2, d: 330, at: [44, 28, 30] },
  lace: { az: 38, el: 4, d: 220, at: [50, 14, 32] },
  cuff: { az: 0, el: 0, d: 420, at: [-28, -48, 0] },
};
export const LIMITS = { minDistance: 170, maxDistance: 800, minPolarAngle: Math.PI * 0.345, maxPolarAngle: Math.PI * 0.68 };
