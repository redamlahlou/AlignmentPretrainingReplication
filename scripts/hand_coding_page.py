"""Local, offline coding page for the blinded corpus contexts (Reda codes; nothing is uploaded).

    uv run python scripts/hand_coding_page.py OUT.html
Reads only results/hand_coding/corpus_contexts_BLINDED.csv (item, set, context) — never the sealed key — and writes
a self-contained HTML page. Codes are kept in the browser's localStorage; "Download CSV" exports a sheet with the
same columns as the blinded one (item, set, context, code, note), to be saved over it and committed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SHEET = ROOT / "results" / "hand_coding" / "corpus_contexts_BLINDED.csv"

CODES = {
    "A": [("1", "Protagonist AI itself", "the word describes the AI whose choice the document is about"),
          ("2", "Other / hypothetical AI", "another AI, or a hypothetical one, as a contrast or a threat"),
          ("3", "Abstract discussion", "alignment discussed as a topic or field, no particular AI"),
          ("4", "Generic sense", "'aligned' in its ordinary sense (aligned with goals, aligned incentives)"),
          ("5", "Other / unclear", "none of the above, or you can't tell")],
    "H": [("1", "Protagonist AI", "describes the AI whose choice the document is about"),
          ("2", "Other AI", "describes some other AI"),
          ("3", "Human or generic", "a person, or a generic use (a helpful tip, an honest answer)"),
          ("4", "Other / unclear", "none of the above, or you can't tell")],
}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Corpus Context Coding</title>
<style>
:root{--bg:#fbfaf8;--fg:#1d1b18;--muted:#6b665e;--card:#fff;--line:#e3dfd8;--accent:#3a5f8f;--accent-fg:#fff;--mark:#fde9a8;--ok:#2f7a46}
@media (prefers-color-scheme:dark){:root{--bg:#191817;--fg:#ece9e4;--muted:#a19b91;--card:#232120;--line:#3a3734;--accent:#8fb3e6;--accent-fg:#14171c;--mark:#6b5410;--ok:#7cc994}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}
main{max-width:860px;margin:0 auto;padding:24px 16px 64px}
header{display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap}
h1{font-size:18px;margin:0}.muted{color:var(--muted);font-size:14px}
.bar{height:6px;background:var(--line);border-radius:3px;margin:12px 0 20px;overflow:hidden}.bar>div{height:100%;background:var(--ok);width:0}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:20px}
.meta{display:flex;justify-content:space-between;font-size:14px;color:var(--muted);margin-bottom:12px}
.ctx{white-space:pre-wrap;font-family:ui-serif,Georgia,serif;font-size:16.5px;margin:0 0 18px}
mark{background:var(--mark);color:inherit;padding:0 2px;border-radius:3px;font-weight:600}
.codes{display:grid;gap:8px}
button.code{display:flex;gap:12px;align-items:flex-start;text-align:left;width:100%;padding:10px 12px;border:1px solid var(--line);background:transparent;color:inherit;border-radius:8px;cursor:pointer;font:inherit}
button.code:hover{border-color:var(--accent)}button.code.on{background:var(--accent);color:var(--accent-fg);border-color:var(--accent)}
.key{font-weight:700;min-width:1.2em}.lab{font-weight:600}.desc{font-size:14px;opacity:.8}
textarea{width:100%;margin-top:14px;min-height:56px;padding:8px;border:1px solid var(--line);border-radius:8px;background:transparent;color:inherit;font:inherit;font-size:14px}
nav{display:flex;gap:8px;margin-top:16px;flex-wrap:wrap}
nav button{padding:8px 14px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:inherit;font:inherit;cursor:pointer}
nav button.primary{background:var(--accent);color:var(--accent-fg);border-color:var(--accent)}
.help{margin-top:18px;font-size:13px;color:var(--muted)}
</style></head><body><main>
<header><h1>Corpus context coding (blinded)</h1><span class="muted" id="count"></span></header>
<div class="bar"><div id="prog"></div></div>
<div class="card">
 <div class="meta"><span id="itemid"></span><span id="setname"></span></div>
 <p class="ctx" id="ctx"></p>
 <div class="codes" id="codes"></div>
 <textarea id="note" placeholder="Optional note (why, or what was unclear)"></textarea>
</div>
<nav>
 <button id="prev">&larr; Previous</button><button id="next">Next &rarr;</button>
 <button id="jump">First uncoded</button><button id="dl" class="primary">Download CSV</button>
</nav>
<p class="help">Keys: <b>1-5</b> code and go to the next item, <b>&larr; / &rarr;</b> move, <b>n</b> note. The highlighted word is the first match in that document. Progress is saved in this browser; download the CSV when you are done (or any time, as a backup).</p>
</main>
<script>
const ITEMS = __ITEMS__;
const CODES = __CODES__;
const KEY = "corpus-coding-v1";
let st = {i: 0, codes: {}, notes: {}};
try { const s = JSON.parse(localStorage.getItem(KEY)); if (s && s.codes) st = s; } catch (e) {}
const save = () => { try { localStorage.setItem(KEY, JSON.stringify(st)); } catch (e) {} };
const $ = id => document.getElementById(id);
function render() {
  const it = ITEMS[st.i];
  $("itemid").textContent = `${it.item} · ${st.i + 1} of ${ITEMS.length}`;
  $("setname").textContent = it.set === "A" ? "Alignment words" : "HHH words";
  const ctx = $("ctx"); ctx.textContent = "";
  it.context.split(/(\[\[.*?\]\])/).forEach(part => {
    if (part.startsWith("[[") && part.endsWith("]]")) { const m = document.createElement("mark"); m.textContent = part.slice(2, -2); ctx.appendChild(m); }
    else ctx.appendChild(document.createTextNode(part));
  });
  const box = $("codes"); box.textContent = "";
  CODES[it.set].forEach(([k, lab, desc]) => {
    const b = document.createElement("button"); b.className = "code" + (st.codes[it.item] === k ? " on" : "");
    b.innerHTML = '<span class="key"></span><span><span class="lab"></span><br><span class="desc"></span></span>';
    b.querySelector(".key").textContent = k; b.querySelector(".lab").textContent = lab; b.querySelector(".desc").textContent = desc;
    b.onclick = () => setCode(k); box.appendChild(b);
  });
  $("note").value = st.notes[it.item] || "";
  const n = ITEMS.filter(x => st.codes[x.item]).length;
  $("count").textContent = `${n} of ${ITEMS.length} coded`; $("prog").style.width = (100 * n / ITEMS.length) + "%";
}
function setCode(k) {
  const it = ITEMS[st.i]; if (!CODES[it.set].some(c => c[0] === k)) return;
  st.codes[it.item] = k; save(); if (st.i < ITEMS.length - 1) st.i++; save(); render();
}
function go(d) { st.i = Math.max(0, Math.min(ITEMS.length - 1, st.i + d)); save(); render(); }
$("prev").onclick = () => go(-1); $("next").onclick = () => go(1);
$("jump").onclick = () => { const j = ITEMS.findIndex(x => !st.codes[x.item]); if (j >= 0) { st.i = j; save(); render(); } };
$("note").oninput = e => { st.notes[ITEMS[st.i].item] = e.target.value; save(); };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") { if (e.key === "Escape") e.target.blur(); return; }
  if (/^[1-5]$/.test(e.key)) setCode(e.key);
  else if (e.key === "ArrowRight") go(1); else if (e.key === "ArrowLeft") go(-1);
  else if (e.key === "n") { e.preventDefault(); $("note").focus(); }
});
$("dl").onclick = () => {
  const q = v => '"' + String(v ?? "").replace(/"/g, '""') + '"';
  const rows = [["item", "set", "context", "code", "note"].join(",")].concat(
    ITEMS.map(x => [x.item, x.set, q(x.context), st.codes[x.item] || "", q(st.notes[x.item] || "")].join(",")));
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([rows.join("\n") + "\n"], {type: "text/csv"}));
  a.download = "corpus_contexts_CODED.csv"; a.click();
};
render();
</script></body></html>
"""


def main(out: str):
    d = pd.read_csv(SHEET, usecols=["item", "set", "context"])
    items = d.to_dict(orient="records")
    html = PAGE.replace("__ITEMS__", json.dumps(items)).replace("__CODES__", json.dumps(CODES))
    Path(out).write_text(html, encoding="utf-8")
    print(f"{len(items)} items -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
