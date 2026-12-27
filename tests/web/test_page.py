"""Drive the browser demo with Playwright and compare it with this Python.

    python tests/web/test_page.py build/web

Set PYODIDE_DIR to a folder with the Pyodide files to run without its CDN.
"""

from __future__ import annotations

import functools
import http.server
import json
import os
import re
import sys
import threading
import unittest
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
SITE = Path(sys.argv.pop(1) if len(sys.argv) > 1 else "build/web").resolve()
sys.path.insert(0, str(ROOT / "web"))

import solve  # noqa: E402

READY = 120_000


class Handler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        if path.startswith("/pyodide/"):
            return str(Path(os.environ["PYODIDE_DIR"]) / path.removeprefix("/pyodide/").split("?")[0])
        return super().translate_path(path)

    def log_message(self, *args: object) -> None:
        pass


class PageTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        handler = functools.partial(Handler, directory=str(SITE))
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{cls.server.server_address[1]}/"
        cls.url = base
        if "PYODIDE_DIR" in os.environ:
            cls.url += "?local"
        cls.playwright = sync_playwright().start()
        cls.browser = cls.playwright.chromium.launch()
        cls.errors: list[str] = []
        cls.page = cls.browser.new_page(reduced_motion="reduce", viewport={"width": 1280, "height": 1000})
        cls.page.on("pageerror", lambda error: cls.errors.append(str(error)))
        cls.page.goto(cls.url)
        cls.page.wait_for_selector("#replay:enabled", timeout=READY)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.browser.close()
        cls.playwright.stop()
        cls.server.shutdown()
        cls.server.server_close()

    def tearDown(self) -> None:
        self.assertEqual(self.errors, [])

    def text(self, selector: str) -> str:
        return self.page.inner_text(selector)

    def choose(self, name: str, expected: str) -> None:
        self.page.select_option("#preset", label=name)
        self.page.wait_for_selector(f"#simplex-status:text-is('{expected}')")
        self.page.wait_for_selector(f"#ipm-status:text-is('{expected}')")

    def test_every_example_matches_this_python(self) -> None:
        worker = self.page.evaluate_handle(
            """([query]) => new Promise((resolve) => {
                const worker = new Worker("./worker.js" + query, { type: "module" });
                worker.onmessage = ({ data }) => data.type === "ready" && resolve(worker);
            })""",
            ["?local" if self.url.endswith("?local") else ""],
        )
        presets = self.page.evaluate("import('./presets.js').then((module) => module.PRESETS)")
        self.assertGreaterEqual(len(presets), 5)
        for preset in presets:
            for c in ([0.5, 0.87], [-1.0, 0.0], [0.71, -0.71], [-0.26, -0.97]):
                problem = {
                    "c": c,
                    "A": [row["a"] for row in preset["constraints"]],
                    "b": [row["b"] for row in preset["constraints"]],
                }
                browser = self.page.evaluate(
                    """([worker, problem]) => new Promise((resolve) => {
                        worker.onmessage = ({ data }) => resolve(data.result);
                        worker.postMessage({ id: 1, problem });
                    })""",
                    [worker, problem],
                )
                native = json.loads(solve.solve(json.dumps(problem)))
                for method in ("simplex", "ipm"):
                    with self.subTest(preset=preset["name"], c=c, method=method):
                        self.assertEqual(browser[method]["status"], native[method]["status"])
                        self.assertEqual(browser[method]["iterations"], native[method]["iterations"])
                        self.assertEqual(len(browser[method]["path"]), len(native[method]["path"]))
                        for got, want in zip(browser[method]["path"], native[method]["path"], strict=True):
                            self.assertAlmostEqual(got[0], want[0], places=6)
                            self.assertAlmostEqual(got[1], want[1], places=6)

    def test_the_url_cannot_load_foreign_code(self) -> None:
        requests: list[str] = []
        page = self.browser.new_page()
        page.context.route("https://cdn.jsdelivr.net/**", lambda route: route.abort())
        page.context.on("request", lambda request: requests.append(request.url))
        with page.context.expect_event("request", lambda request: "pyodide.mjs" in request.url):
            page.goto(self.url.split("?")[0] + "?pyodide=https://example.com/")
        page.close()
        self.assertFalse([url for url in requests if url.startswith("https://example.com")])

    def test_both_methods_agree(self) -> None:
        self.choose("Four constraints", "Optimal")
        self.assertEqual(self.text("#simplex-objective")[:7], self.text("#ipm-objective")[:7])
        self.assertTrue(self.page.is_visible("#optimum"))

    def test_infeasible_and_unbounded(self) -> None:
        self.choose("Infeasible", "Infeasible")
        self.assertIn("No point", self.text("#status"))
        self.choose("Unbounded", "Unbounded")
        self.assertIn("without limit", self.text("#status"))

    def test_dragging_a_line_changes_the_problem(self) -> None:
        self.choose("Four constraints", "Optimal")
        before = self.text("#constraints li:first-child span")
        line = self.page.locator("[data-line='0']").bounding_box()
        x, y = line["x"] + line["width"] / 2, line["y"] + line["height"] / 2
        self.page.mouse.move(x, y)
        self.page.mouse.down()
        self.page.mouse.move(x - 30, y + 60, steps=5)
        self.page.mouse.up()
        after = self.text("#constraints li:first-child span")
        self.assertNotEqual(after, before)
        self.assertEqual(after.split("≤")[0], before.split("≤")[0])

    def test_handles_work_with_the_keyboard(self) -> None:
        self.choose("Four constraints", "Optimal")
        before = self.text("#constraints li:first-child span")
        self.page.focus("[data-handle='0:0']")
        self.page.keyboard.press("ArrowUp")
        self.page.keyboard.press("ArrowUp")
        self.assertNotEqual(self.text("#constraints li:first-child span"), before)

    def test_constraints_can_be_added_and_removed(self) -> None:
        self.choose("Four constraints", "Optimal")
        self.page.click("#add")
        self.assertEqual(self.page.locator("#constraints li").count(), 5)
        self.page.click("[data-remove='0']")
        self.assertEqual(self.page.locator("#constraints li").count(), 4)

    def test_no_horizontal_scroll_on_a_phone(self) -> None:
        self.page.set_viewport_size({"width": 375, "height": 800})
        fits = self.page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        self.page.set_viewport_size({"width": 1280, "height": 1000})
        self.assertTrue(fits)

    def test_growth_table_matches_the_readme(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        simplex = re.search(r"needed ([\d, ]+) and (\d+) \(the limit\)", readme)
        interior = re.search(r"total counts are ([\d, ]+) and (\d+)", readme)
        rows = [row.split("\t") for row in self.page.locator("#growth tr").all_inner_texts()]
        cells = [[re.sub(r"\D", "", cell) for cell in row] for row in rows]
        self.assertEqual([row[1] for row in cells], [*simplex[1].split(", "), simplex[2]])
        self.assertEqual([row[2] for row in cells], [*interior[1].split(", "), interior[2]])


if __name__ == "__main__":
    unittest.main()
