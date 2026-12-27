import { VIEW, describe, distinct, inside, region, round, segment, through } from "./geometry.js";
import { PRESETS } from "./presets.js";

const $ = (id) => document.getElementById(id);
const SVG = "http://www.w3.org/2000/svg";
const integer = new Intl.NumberFormat("en");
const MAX_HANDLES = 8;
const MAX_CONSTRAINTS = 30;
const STILL = window.matchMedia("(prefers-reduced-motion: reduce)");

// Iterations of the scaling run in the README.
const GROWTH = [[20, 81, 23], [40, 421, 26], [80, 2448, 27], [160, 10000, 29]];

let constraints = [];
let result = null;
let requestId = 0;
let busy = false;
let queued = false;
let ready = false;
let animateNext = true;
let animation = 0;

const pageUrl = new URL(window.location);
const pyodide = pageUrl.searchParams.get("pyodide");
const worker = new Worker(`./worker.js${pyodide ? `?pyodide=${encodeURIComponent(pyodide)}` : ""}`, { type: "module" });

// y grows upwards in the problem and downwards on the screen.
const flip = ([x, y]) => [x, VIEW - y];
const text = (points) => points.map((point) => flip(point).map((value) => value.toFixed(4)).join(",")).join(" ");
const clamp = (value) => Math.min(VIEW, Math.max(0, value));

function element(name, attributes) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
}

function objective() {
  const angle = (Number($("angle").value) * Math.PI) / 180;
  return [round(Math.cos(angle)), round(Math.sin(angle))];
}

function drawGrid() {
  for (let i = 0; i <= VIEW; i += 1) {
    $("grid").append(
      element("line", { x1: i, x2: i, y1: 0, y2: VIEW, class: i ? "" : "axis" }),
      element("line", { x1: 0, x2: VIEW, y1: i, y2: i, class: i === VIEW ? "axis" : "" }),
    );
    if (i % 2 === 0) {
      const below = element("text", { x: i, y: VIEW + 0.4, "text-anchor": "middle" });
      below.textContent = i;
      $("grid").append(below);
      if (i) {
        const left = element("text", { x: -0.15, y: VIEW - i + 0.1, "text-anchor": "end" });
        left.textContent = i;
        $("grid").append(left);
      }
    }
  }
}

function drawProblem() {
  $("region").setAttribute("points", text(region(constraints)));
  const lines = document.createDocumentFragment();
  constraints.forEach((constraint, index) => {
    const ends = segment(constraint);
    if (!ends) return;
    const [[x1, y1], [x2, y2]] = ends.map(flip);
    lines.append(
      element("line", { x1, y1, x2, y2, class: "constraint" }),
      element("line", { x1, y1, x2, y2, class: "grab", "data-line": index }),
    );
  });
  $("lines").replaceChildren(lines);
  drawHandles();

  const c = objective();
  $("objective").textContent = describe({ a: c, b: 0 }).split(" ≤")[0] || "0";
  $("arrow").setAttribute("transform", `rotate(${-Number($("angle").value)})`);
}

function drawHandles() {
  const focused = document.activeElement?.dataset?.handle;
  const nodes = document.createDocumentFragment();
  if (constraints.length <= MAX_HANDLES) {
    constraints.forEach((constraint, index) => {
      const ends = segment(constraint, 0.35, VIEW - 0.35);
      ends?.forEach((end, which) => {
        const [cx, cy] = flip(end);
        nodes.append(element("circle", {
          cx, cy, r: 0.17, class: "handle", "data-handle": `${index}:${which}`, tabindex: 0,
          role: "button", "aria-label": `End ${which + 1} of constraint ${index + 1}. Use the arrow keys to move it`,
        }));
      });
    });
  }
  $("handles").replaceChildren(nodes);
  if (focused) $("handles").querySelector(`[data-handle="${focused}"]`)?.focus();
}

function drawList() {
  const items = document.createDocumentFragment();
  constraints.slice(0, MAX_HANDLES).forEach((constraint, index) => {
    const item = document.createElement("li");
    const formula = document.createElement("span");
    formula.textContent = describe(constraint);
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "remove";
    remove.textContent = "×";
    remove.dataset.remove = index;
    remove.setAttribute("aria-label", `Remove ${describe(constraint)}`);
    item.append(formula, remove);
    items.append(item);
  });
  if (constraints.length > MAX_HANDLES) {
    const item = document.createElement("li");
    item.className = "more";
    item.textContent = `and ${constraints.length - MAX_HANDLES} more`;
    items.append(item);
  }
  $("constraints").replaceChildren(items);
  $("add").disabled = constraints.length >= MAX_CONSTRAINTS;
}

function drawPath(name, points, count) {
  const nodes = document.createDocumentFragment();
  points.slice(0, count).forEach((point, index) => {
    const [cx, cy] = flip(point);
    if (index) {
      const [x1, y1] = flip(points[index - 1]);
      const outside = !inside(points[index - 1], constraints);
      nodes.append(element("line", { x1, y1, x2: cx, y2: cy, class: outside ? "outside" : "" }));
    }
    nodes.append(element("circle", { cx, cy, r: 0.085 }));
  });
  $(`${name}-path`).replaceChildren(nodes);
}

function drawPaths(progress = 1) {
  for (const name of ["simplex", "ipm"]) {
    const points = result ? distinct(result[name].path) : [];
    drawPath(name, points, Math.max(1, Math.ceil(points.length * progress)));
  }
  const best = result?.simplex.x;
  $("optimum").style.display = best && progress === 1 ? "" : "none";
  $("level").style.display = best ? "" : "none";
  if (best) {
    const [cx, cy] = flip(best);
    $("optimum").setAttribute("cx", cx);
    $("optimum").setAttribute("cy", cy);
    const c = objective();
    const [x1, y1] = flip([best[0] - 30 * c[1], best[1] + 30 * c[0]]);
    const [x2, y2] = flip([best[0] + 30 * c[1], best[1] - 30 * c[0]]);
    for (const [key, value] of Object.entries({ x1, y1, x2, y2 })) $("level").setAttribute(key, value);
  }
}

function animate() {
  cancelAnimationFrame(animation);
  if (STILL.matches) {
    drawPaths();
    return;
  }
  const start = performance.now();
  const longest = Math.max(distinct(result.simplex.path).length, distinct(result.ipm.path).length);
  const duration = Math.min(2600, 260 * longest);
  const tick = (now) => {
    const progress = Math.min(1, (now - start) / duration);
    drawPaths(progress);
    if (progress < 1) animation = requestAnimationFrame(tick);
  };
  animation = requestAnimationFrame(tick);
}

function showResult() {
  const names = { optimal: "Optimal", infeasible: "Infeasible", unbounded: "Unbounded", max_iterations: "Iteration limit", numerical_error: "Numerical error" };
  for (const name of ["simplex", "ipm"]) {
    const { status, objective: value, x, iterations, path } = result[name];
    $(`${name}-status`).textContent = names[status];
    $(`${name}-objective`).textContent = value === null ? "-" : value.toFixed(6);
    $(`${name}-x`).textContent = x ? `(${x.map((entry) => entry.toFixed(3)).join(", ")})` : "-";
    $(`${name}-iterations`).textContent = iterations;
    const count = distinct(path).length;
    $(`${name}-drawn`).textContent = count ? `${count} ${count === 1 ? "point" : "points"}` : "nothing";
  }
  const { status } = result.simplex;
  if (status !== result.ipm.status) {
    $("status").textContent = "The two methods do not agree on this problem.";
    return;
  }
  $("status").textContent = {
    optimal: "Both methods stop at the marked corner.",
    infeasible: "No point satisfies every constraint.",
    unbounded: "The objective can grow without limit inside the region.",
  }[status] ?? names[status];
}

function request() {
  if (!ready) return;
  if (busy) {
    queued = true;
    return;
  }
  busy = true;
  requestId += 1;
  worker.postMessage({
    id: requestId,
    problem: { c: objective(), A: constraints.map(({ a }) => a), b: constraints.map(({ b }) => b) },
  });
}

worker.onmessage = ({ data }) => {
  if (data.type === "ready") {
    ready = true;
    $("replay").disabled = false;
    request();
    return;
  }
  if (data.type === "failed") {
    $("status").textContent = `Python could not start: ${data.message}`;
    return;
  }
  busy = false;
  if (queued) {
    // The problem changed while Python was working, so this answer is old.
    queued = false;
    request();
    if (data.type !== "solved" || animateNext) return;
  }
  if (data.type === "error") {
    $("status").textContent = data.message;
    return;
  }
  result = data.result;
  showResult();
  if (animateNext) {
    animateNext = false;
    animate();
  } else {
    cancelAnimationFrame(animation);
    drawPaths();
  }
};
worker.onerror = (event) => {
  $("status").textContent = `Python could not start: ${event.message || "the worker failed"}`;
};

function changed({ list = true } = {}) {
  drawProblem();
  if (list) drawList();
  request();
}

function loadPreset(index) {
  constraints = structuredClone(PRESETS[index].constraints);
  $("angle").value = PRESETS[index].angle;
  result = null;
  animateNext = true;
  drawPaths();
  changed();
}

function pointer(event) {
  const point = new DOMPoint(event.clientX, event.clientY).matrixTransform($("plot").getScreenCTM().inverse());
  return [point.x, VIEW - point.y];
}

function moveEnd(index, which, target) {
  const ends = segment(constraints[index], 0.35, VIEW - 0.35);
  if (!ends) return;
  const moved = target.map(clamp);
  const other = ends[1 - which];
  if (Math.hypot(moved[0] - other[0], moved[1] - other[1]) < 1) return;
  constraints[index] = which === 0 ? through(moved, other) : through(other, moved);
}

let drag = null;
$("plot").addEventListener("pointerdown", (event) => {
  const { handle, line } = event.target.dataset;
  if (handle) {
    const [index, which] = handle.split(":").map(Number);
    // Hold the other end still during the whole drag.
    drag = { index, which, fixed: segment(constraints[index], 0.35, VIEW - 0.35)[1 - which] };
  } else if (line) {
    drag = { index: Number(line), from: pointer(event), b: constraints[Number(line)].b };
  } else {
    return;
  }
  event.preventDefault();
  $("plot").setPointerCapture(event.pointerId);
});
$("plot").addEventListener("pointermove", (event) => {
  if (!drag) return;
  const at = pointer(event);
  if (drag.from) {
    const { a } = constraints[drag.index];
    const b = round(drag.b + a[0] * (at[0] - drag.from[0]) + a[1] * (at[1] - drag.from[1]));
    if (!segment({ a, b }, 0.35, VIEW - 0.35)) return;
    constraints[drag.index] = { a, b };
  } else {
    const moved = at.map(clamp);
    if (Math.hypot(moved[0] - drag.fixed[0], moved[1] - drag.fixed[1]) < 1) return;
    constraints[drag.index] = drag.which === 0 ? through(moved, drag.fixed) : through(drag.fixed, moved);
  }
  changed();
});
for (const name of ["pointerup", "pointercancel"]) $("plot").addEventListener(name, () => { drag = null; });

$("handles").addEventListener("keydown", (event) => {
  const step = { ArrowLeft: [-0.1, 0], ArrowRight: [0.1, 0], ArrowUp: [0, 0.1], ArrowDown: [0, -0.1] }[event.key];
  const handle = event.target.dataset.handle;
  if (!step || !handle) return;
  event.preventDefault();
  const [index, which] = handle.split(":").map(Number);
  const end = segment(constraints[index], 0.35, VIEW - 0.35)[which];
  moveEnd(index, which, [end[0] + step[0], end[1] + step[1]]);
  changed();
});

PRESETS.forEach(({ name }, index) => $("preset").add(new Option(name, index)));
$("preset").addEventListener("change", () => loadPreset(Number($("preset").value)));
$("angle").addEventListener("input", () => changed({ list: false }));
$("replay").addEventListener("click", () => result && animate());
$("constraints").addEventListener("click", (event) => {
  const index = event.target.dataset.remove;
  if (index === undefined) return;
  constraints.splice(Number(index), 1);
  changed();
});
$("add").addEventListener("click", () => {
  const angle = Math.random() * 2 * Math.PI;
  const a = [round(Math.cos(angle)), round(Math.sin(angle))];
  constraints.unshift({ a, b: round(a[0] * 5 + a[1] * 5 + 1.5 + Math.random() * 2) });
  changed();
});

for (const [n, simplex, ipm] of GROWTH) {
  const row = document.createElement("tr");
  for (const [value, name] of [[n], [simplex, "simplex"], [ipm, "ipm"]]) {
    const data = document.createElement("td");
    if (name) {
      const bar = document.createElement("i");
      bar.className = `bar ${name}`;
      bar.style.width = `${(value / 10000) * 100}%`;
      data.append(bar);
    }
    data.append(value === 10000 ? "10,000, limit" : integer.format(value));
    row.append(data);
  }
  $("growth").append(row);
}

drawGrid();
loadPreset(0);
