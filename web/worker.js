const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

// With ?local the tests can run without the CDN. Pyodide then comes from this site.
const local = new URL(self.location).searchParams.has("local");
const base = local ? new URL("/pyodide/", self.location).href : PYODIDE;

async function start() {
  const { loadPyodide } = await import(`${base}pyodide.mjs`);
  const pyodide = await loadPyodide({ indexURL: base });
  await pyodide.loadPackage("numpy");
  const response = await fetch("./opt_solver.zip");
  if (!response.ok) throw new Error("could not load opt_solver");
  pyodide.unpackArchive(await response.arrayBuffer(), "zip");
  const solve = pyodide.pyimport("solve").solve;
  self.postMessage({ type: "ready" });
  return solve;
}

const ready = start();
ready.catch((error) => self.postMessage({ type: "failed", message: String(error?.message || error) }));

self.onmessage = async ({ data }) => {
  try {
    const solve = await ready;
    self.postMessage({ type: "solved", id: data.id, result: JSON.parse(solve(JSON.stringify(data.problem))) });
  } catch (error) {
    self.postMessage({ type: "error", id: data.id, message: String(error?.message || error) });
  }
};
