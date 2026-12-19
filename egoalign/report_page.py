"""Page template, styles and script for `egoalign.report`."""

STYLE = '''
:root{color-scheme:light;--page:#f4f5f7;--card:#fff;--ink:#16181d;
--soft:#5c626d;--line:#e1e4e9;--blue:#257de0;--orange:#f47230;--grey:#8a919c;
--warn:#8a5a00;--bad:#b3261e;--good:#0a7a1c}
@media(prefers-color-scheme:dark){:root{color-scheme:dark;--page:#101114;
--card:#191919;--ink:#efefef;--soft:#a3a8b1;--line:#30333a;--blue:#338ced;
--orange:#e76624;--grey:#858b96;--warn:#f0b849;--bad:#ff8a80;--good:#5fd071}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);
font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1080px;margin:auto;padding:48px 24px 64px}
h1{font-size:20px;font-weight:600;margin:0 0 28px}
h2{font-size:21px;margin:0 0 4px}h3{font-size:16px;margin:0 0 6px}
p{margin:0 0 16px;color:var(--soft);max-width:68ch}
.verdict strong{display:block;font-size:clamp(34px,6vw,54px);line-height:1.08;
letter-spacing:-.02em;margin-bottom:12px}
.verdict p{font-size:18px;color:var(--ink);margin-bottom:28px}
.below strong{color:var(--bad)}.unsure strong{color:var(--warn)}
.meets strong{color:var(--good)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));
gap:1px;background:var(--line);border:1px solid var(--line);border-radius:10px;
overflow:hidden}
.tile{background:var(--card);padding:18px 20px}
.tile span,.tile small{display:block;color:var(--soft);font-size:14px}
.tile small+small{margin-top:2px}
.tile strong{display:block;font-size:30px;line-height:1.3}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:26px 28px;margin-top:20px}
.pair{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,400px),
1fr));gap:20px 32px}
.split{display:grid;grid-template-columns:minmax(0,3fr) minmax(0,2fr);gap:36px;
align-items:center}
@media(max-width:720px){.split{grid-template-columns:1fr}
section{padding:22px 18px}main{padding:32px 14px}}
figure{margin:0}figcaption{font-weight:600;margin-bottom:6px}
svg{display:block;width:100%;height:auto;font-size:13px;overflow:visible}
figure svg{max-width:540px}
figure svg[viewBox="0 0 330 330"]{max-width:420px}
text{fill:var(--ink)}.tick{fill:var(--soft);font-size:12px}
.value{font-weight:600}.grid{stroke:var(--line)}
.target{stroke:var(--ink);stroke-dasharray:4 4}
.hit{fill:transparent}.range{stroke-width:2;stroke:var(--grey)}
.dot{fill:var(--grey);stroke:var(--card);stroke-width:2}
.policy .range{stroke:var(--blue)}.policy .dot{fill:var(--blue)}
.policy text{font-weight:700}
.area{fill:none;stroke:var(--line)}
.lifted circle:last-child{fill:var(--blue)}
.mixed circle:last-child{fill:var(--card);stroke:var(--blue);stroke-width:2}
.failed path{stroke:var(--orange);stroke-width:2.5;stroke-linecap:round}
polyline{fill:none;stroke-width:2}.band{opacity:.14}
.normal polyline{stroke:var(--blue)}.normal .band{fill:var(--blue)}
.disturb polyline{stroke:var(--orange)}.disturb .band{fill:var(--orange)}
[data-tip]{outline:none}[data-tip]:focus-visible .hit,
rect[data-tip]:hover,rect[data-tip]:focus-visible{fill:var(--ink);
fill-opacity:.06}
.legend{display:flex;flex-wrap:wrap;gap:6px 20px;margin-bottom:14px;
font-size:14px}
.key{display:inline-flex;align-items:center;gap:7px}
.key i{width:11px;height:11px;border-radius:50%;background:var(--blue)}
.key.mixed i{background:none;border:2px solid var(--blue)}
.key.disturb i{background:var(--orange)}
.key b{color:var(--orange);font-size:20px;line-height:1}
aside{border-top:1px solid var(--line);padding-top:16px}aside p{margin:0}
details{margin-top:16px;font-size:14px}summary{cursor:pointer;
color:var(--soft)}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;
margin-top:10px;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:8px 14px 8px 0;border-bottom:1px solid
var(--line)}th{color:var(--soft);font-weight:500}
footer{color:var(--soft);font-size:14px;margin-top:24px}footer p{max-width:80ch}
#tip{position:fixed;pointer-events:none;background:var(--ink);
color:var(--card);font-size:13px;padding:6px 10px;border-radius:6px;
max-width:260px;opacity:0}
'''

SCRIPT = '''
const tip=document.getElementById('tip');
function show(el,x,y){tip.textContent=el.dataset.tip;tip.style.opacity=1;
const b=tip.getBoundingClientRect();
tip.style.left=Math.max(8,Math.min(x+12,innerWidth-b.width-8))+'px';
tip.style.top=Math.max(8,y-b.height-12)+'px'}
function hide(){tip.style.opacity=0}
document.addEventListener('pointermove',e=>{
const el=e.target.closest('[data-tip]');
el?show(el,e.clientX,e.clientY):hide()});
document.addEventListener('focusin',e=>{const el=e.target.closest('[data-tip]');
if(el){const b=el.getBoundingClientRect();show(el,b.left+b.width/2,b.top)}});
document.addEventListener('focusout',hide);
'''

PAGE = '''<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{style}</style></head><body><main>
<h1>{title}</h1>
<div class="verdict {css}"><strong>{headline}</strong><p>{why}</p></div>
<div class="tiles">{tiles}</div>{sections}
<footer><p>All results are from simulation, where the cup is a plain box. Test
seeds {seeds}. Intervals are 95% Wilson intervals over cup positions. With
several training runs, the rate is their average and each position still counts
once, so extra runs do not narrow the interval. It does not cover how much the
score changes from one training run to the next.</p></footer>
</main><div id="tip" role="status"></div><script>{script}</script></body></html>
'''
