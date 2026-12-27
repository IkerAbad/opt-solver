// Plane geometry for the drawing. Every constraint is a1 x + a2 y <= b.

export const VIEW = 10;
const FAR = 1000;

export const round = (value, digits = 2) => Number(value.toFixed(digits)) + 0;

// Clips the first quadrant with every constraint. The result reaches FAR when
// the region is unbounded, and is empty when no point satisfies them all.
export function region(constraints) {
  let polygon = [[0, 0], [FAR, 0], [FAR, FAR], [0, FAR]];
  for (const { a, b } of constraints) {
    const next = [];
    for (let i = 0; i < polygon.length; i += 1) {
      const p = polygon[i];
      const q = polygon[(i + 1) % polygon.length];
      const fp = a[0] * p[0] + a[1] * p[1] - b;
      const fq = a[0] * q[0] + a[1] * q[1] - b;
      if (fp <= 0) next.push(p);
      if ((fp < 0 && fq > 0) || (fp > 0 && fq < 0)) {
        const t = fp / (fp - fq);
        next.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
      }
    }
    polygon = next;
    if (!polygon.length) break;
  }
  return polygon;
}

// The part of a x + b y = c inside the square [low, high] x [low, high].
export function segment({ a, b }, low = 0, high = VIEW) {
  const norm = a[0] ** 2 + a[1] ** 2;
  const middle = (low + high) / 2;
  const shift = (b - a[0] * middle - a[1] * middle) / norm;
  const point = [middle + a[0] * shift, middle + a[1] * shift];
  const direction = [-a[1], a[0]];
  let start = -Infinity;
  let end = Infinity;
  for (let i = 0; i < 2; i += 1) {
    if (Math.abs(direction[i]) < 1e-12) {
      if (point[i] < low || point[i] > high) return null;
      continue;
    }
    const t1 = (low - point[i]) / direction[i];
    const t2 = (high - point[i]) / direction[i];
    start = Math.max(start, Math.min(t1, t2));
    end = Math.min(end, Math.max(t1, t2));
  }
  if (start >= end) return null;
  return [start, end].map((t) => [point[0] + t * direction[0], point[1] + t * direction[1]]);
}

// The constraint through p and q that keeps its feasible side on the left.
export function through(p, q) {
  const dx = q[0] - p[0];
  const dy = q[1] - p[1];
  const length = Math.hypot(dx, dy);
  const a = [round(dy / length), round(-dx / length)];
  return { a, b: round(a[0] * p[0] + a[1] * p[1]) };
}

export function inside([x, y], constraints) {
  return x >= -1e-6 && y >= -1e-6 && constraints.every(({ a, b }) => a[0] * x + a[1] * y <= b + 1e-6);
}

// Drops consecutive repeated points.
export function distinct(path) {
  return path.filter((point, i) => i === 0 || Math.hypot(point[0] - path[i - 1][0], point[1] - path[i - 1][1]) > 1e-6);
}

export function describe({ a, b }) {
  const terms = [];
  for (const [value, name] of [[a[0], "x"], [a[1], "y"]]) {
    if (value === 0) continue;
    const size = Math.abs(value) === 1 ? "" : `${Math.abs(value)} `;
    if (!terms.length) terms.push(`${value < 0 ? "−" : ""}${size}${name}`);
    else terms.push(`${value < 0 ? "−" : "+"} ${size}${name}`);
  }
  return `${terms.join(" ")} ≤ ${b < 0 ? "−" : ""}${Math.abs(b)}`;
}
