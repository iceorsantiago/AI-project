"""Build a single self-contained HTML file of the deck (presentation/StackScout_slides.html).

Keys: → / space / click = next (reveals click steps first), ← = back, Home/End, F = fullscreen,
N = speaker notes. The live replay slide is clickable here: click a case to inspect it.
Print (Ctrl+P, landscape, no margins) gives one slide per page.
    python presentation/build_html.py
"""
import base64
import html as htmllib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
deck = json.loads((HERE / "project/deck.json").read_text())
css = (HERE / "project/deck.css").read_text()
slides = "\n".join((HERE / "project/slides" / f"{sid}.html").read_text() for sid in deck["order"])
# Images uploaded to the live deck as /_blob/<id> are embedded from presentation/assets.
blobs = json.loads((HERE / "assets/blobs.json").read_text())
def _blob(m):
    data = base64.b64encode((HERE / "assets" / blobs[m.group(1)]).read_bytes()).decode()
    return f'src="data:image/png;base64,{data}"'
slides = re.sub(r'src="/_blob/([0-9a-f]+)"', _blob, slides)
# <x-embed> (a sandboxed live page in Slides) becomes an iframe, loaded each time its slide is shown.
def _embed(m):
    return (f'<iframe class="embed" sandbox="allow-scripts" {m.group(1)} '
            f'data-doc="{htmllib.escape(m.group(2), quote=True)}" frameborder="0"></iframe>')
slides = re.sub(r"<x-embed ([^>]*)>(.*?)</x-embed>", _embed, slides, flags=re.S)
fonts = "&".join(f["href"].split("?", 1)[1].replace("&display=swap", "") for f in deck["faces"].values())

VIEWER = """
html, body { margin: 0; height: 100%; background: #1A0709; overflow: hidden; }
#stage { position: absolute; left: 50%; top: 50%; width: 1920px; height: 1080px; transform-origin: center; }
#stage > section { position: absolute; inset: 0; width: 1920px; height: 1080px; box-sizing: border-box; overflow: hidden; display: none; }
#stage > section.on { display: flex; }
section aside { display: none; }
x-shape { display: block; }
iframe.embed { position: absolute; border: 0; background: transparent; }
.fragment.visible { opacity: 1; }
x-shape[kind=arrow-right] { clip-path: polygon(0 30%, 55% 30%, 55% 0, 100% 50%, 55% 100%, 55% 70%, 0 70%); }
#bar { position: fixed; right: 16px; bottom: 12px; font: 14px Inter, Arial, sans-serif; color: #B89A9C; user-select: none; }
#notes { position: fixed; left: 0; right: 0; bottom: 0; max-height: 34%; overflow: auto; background: rgba(26,7,9,.94);
  color: #FBEAEA; font: 18px/1.5 Inter, Arial, sans-serif; padding: 18px 28px; display: none; }
@media print {
  @page { size: 1920px 1080px; margin: 0; }
  html, body { height: auto; overflow: visible; background: none; }
  #stage { position: static; transform: none !important; width: auto; height: auto; }
  #stage > section { position: relative; display: flex !important; page-break-after: always; animation: none; }
  #stage * { animation: none !important; }
  .fragment { opacity: 1 !important; transform: none !important; }
  #bar, #notes { display: none !important; }
}
"""

JS = """
const S = [...document.querySelectorAll('#stage > section')], bar = document.getElementById('bar'), notes = document.getElementById('notes');
let i = Math.max(0, Math.min(S.length - 1, (parseInt(location.hash.replace('#slide-', '')) || 1) - 1));
const frags = s => [...s.querySelectorAll('.fragment')];
function fit() { const k = Math.min(innerWidth / 1920, innerHeight / 1080); document.getElementById('stage').style.transform = `translate(-50%,-50%) scale(${k})`; }
function show(n, allVisible) { i = Math.max(0, Math.min(S.length - 1, n));
  S.forEach((s, j) => { s.classList.toggle('on', j === i);
    s.querySelectorAll('iframe.embed').forEach(f => { if (j === i) f.srcdoc = f.dataset.doc; else f.removeAttribute('srcdoc'); }); });
  frags(S[i]).forEach(f => f.classList.toggle('visible', !!allVisible));
  bar.textContent = `${i + 1} / ${S.length}`; const a = S[i].querySelector('aside'); notes.textContent = a ? a.textContent : '';
  history.replaceState(null, '', '#slide-' + (i + 1)); }
function next() { const f = frags(S[i]).find(f => !f.classList.contains('visible')); if (f) f.classList.add('visible'); else show(i + 1); }
function prev() { const v = frags(S[i]).filter(f => f.classList.contains('visible')); if (v.length) v[v.length - 1].classList.remove('visible'); else show(i - 1, true); }
addEventListener('keydown', e => {
  if (['ArrowRight', 'PageDown', ' ', 'Enter'].includes(e.key)) next();
  else if (['ArrowLeft', 'PageUp', 'Backspace'].includes(e.key)) prev();
  else if (e.key === 'Home') show(0); else if (e.key === 'End') show(S.length - 1);
  else if (e.key === 'f' || e.key === 'F') document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  else if (e.key === 'n' || e.key === 'N') notes.style.display = notes.style.display === 'block' ? 'none' : 'block';
});
addEventListener('click', e => { if (!notes.contains(e.target)) (e.clientX < innerWidth / 4 ? prev : next)(); });
addEventListener('resize', fit); fit(); show(i);
"""

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{deck['title']}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?{fonts}&display=swap">
<style>
{css}
{VIEWER}
</style>
</head>
<body>
<div id="stage">
{slides}
</div>
<div id="bar"></div>
<div id="notes"></div>
<script>{JS}</script>
</body>
</html>
"""
out = HERE / "StackScout_slides.html"
out.write_text(html, encoding="utf-8")
print(f"{out} ({len(deck['order'])} slides, {len(html) // 1024} KB)")
