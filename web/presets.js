import { round } from "./geometry.js";

const sides = (count) =>
  Array.from({ length: count }, (_, i) => {
    const angle = (2 * Math.PI * i) / count + 0.05;
    const a = [round(Math.cos(angle)), round(Math.sin(angle))];
    return { a, b: round(a[0] * 5 + a[1] * 5 + 4) };
  });

export const PRESETS = [
  { name: "24 sides", angle: 60, constraints: sides(24) },
  { name: "Four constraints", angle: 40, constraints: [
    { a: [0.45, 0.89], b: 8 }, { a: [0.89, 0.45], b: 8.4 }, { a: [-0.71, 0.71], b: 3.2 }, { a: [1, 0], b: 8.2 },
  ] },
  { name: "The origin is not allowed", angle: 250, constraints: [
    { a: [-0.8, -0.6], b: -4 }, { a: [0.6, 0.8], b: 8.6 }, { a: [0.97, -0.24], b: 7 }, { a: [-0.37, 0.93], b: 5.4 },
  ] },
  { name: "Infeasible", angle: 45, constraints: [{ a: [0.71, 0.71], b: 4 }, { a: [-0.6, -0.8], b: -7.5 }] },
  { name: "Unbounded", angle: 45, constraints: [{ a: [-0.89, 0.45], b: 1.4 }, { a: [0.32, -0.95], b: 1.6 }] },
];
