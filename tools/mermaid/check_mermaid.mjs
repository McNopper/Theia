// check_mermaid.mjs - parse and render every ```mermaid block of a repository with Mermaid v13.
//
//   node check_mermaid.mjs <repo-root> [--only=<substring>] [--svg=<dir>]
//
// Extracts every fenced mermaid block from the tracked Markdown files (git ls-files), parses and
// renders each one with Mermaid 13 (the grid layout registered), and exits 1 when a block does not
// parse or render. --svg additionally writes the rendered SVG of every block to a directory, for a
// local visual check in a browser. Exit codes: 0 clean, 1 a block failed, 2 usage or an unclosed fence.
import { readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { join, basename, isAbsolute, resolve } from "node:path";
import { execFileSync } from "node:child_process";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const mermaid = (await import("mermaid")).default;
const gridLayouts = (await import("@mermaid-js/layout-grid")).default;

const [, , rootArg, ...flags] = process.argv;
if (!rootArg) {
  console.error("usage: node check_mermaid.mjs <repo-root> [--only=<substring>] [--svg=<dir>]");
  process.exit(2);
}
const root = isAbsolute(rootArg) ? resolve(rootArg) : resolve(join(process.cwd(), rootArg));
const only = (flags.find((f) => f.startsWith("--only=")) || "").slice(7);
const svgDir = (flags.find((f) => f.startsWith("--svg=")) || "").slice(6);

// Rendering measures text, so it needs a DOM; jsdom provides one without a browser.
const { JSDOM } = require("jsdom");
const window = new JSDOM("<!doctype html><html><body></body></html>", { pretendToBeVisual: true }).window;
for (const k of ["window", "document", "navigator", "DOMParser", "Element", "HTMLElement", "SVGElement", "Node", "Text",
                 "getComputedStyle", "MutationObserver", "DocumentFragment", "customElements", "Image", "self"]) {
  if (window[k] !== undefined && globalThis[k] === undefined) globalThis[k] = window[k];
}

mermaid.registerLayoutLoaders(gridLayouts);
mermaid.initialize({ startOnLoad: false, securityLevel: "loose" });

// The git executable: `git` from PATH, or the one CMake found (GIT environment variable).
const files = execFileSync(process.env.GIT || "git", ["ls-files", "*.md"], { cwd: root, encoding: "utf8" }).split("\n").filter(Boolean);
const blocks = [];
let unclosed = false;
for (const f of files) {
  const lines = readFileSync(join(root, f), "utf8").split(/\r?\n/);
  let inBlock = false, start = 0, buf = [];
  for (let i = 0; i < lines.length; i++) {
    const ln = lines[i];
    if (!inBlock && /^\s*(```|~~~)\s*mermaid\s*$/i.test(ln)) { inBlock = true; start = i + 1; buf = []; continue; }
    if (inBlock && /^\s*(```|~~~)\s*$/.test(ln)) { inBlock = false; blocks.push({ file: f, line: start, src: buf.join("\n") }); continue; }
    if (inBlock) buf.push(ln);
  }
  if (inBlock) { console.error(`UNCLOSED mermaid fence: ${f}:${start}`); unclosed = true; }
}

let ok = 0;
const failed = [];
for (const b of blocks) {
  const id = `${b.file}:${b.line}`;
  if (only && !id.includes(only)) continue;
  try {
    const parsed = await mermaid.parse(b.src);
    const rendered = await mermaid.render(`m${ok}`, b.src);
    if (!rendered?.svg || rendered.svg.length < 50) throw new Error("empty svg");
    ok++;
    console.log(`OK   ${id}  ${parsed?.diagramType ?? "?"}`);
    if (svgDir) {
      mkdirSync(svgDir, { recursive: true });
      const name = `${basename(b.file, ".md").replace(/[^A-Za-z0-9_-]/g, "_")}__${b.line}.svg`;
      writeFileSync(join(svgDir, name), rendered.svg);
    }
  } catch (e) {
    failed.push(id);
    console.log(`FAIL ${id}: ${String(e?.message || e).split("\n")[0].slice(0, 200)}`);
  }
}
const mermaidVersion = JSON.parse(readFileSync(join(root, "tools/mermaid/node_modules/mermaid/package.json"), "utf8")).version;
console.log(`mermaid ${mermaidVersion}: ${blocks.length} blocks in ${files.length} documents, ${ok} rendered, ${failed.length} failed`);
if (failed.length) {
  console.log("failed: " + failed.join(", "));
  process.exitCode = 1;
} else if (unclosed) {
  process.exitCode = 2;
}
