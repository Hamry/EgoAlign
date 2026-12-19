// Screenshots scene.html with headless Chrome: node capture.mjs OUT_DIR [fps | t,t,...]
import {spawn} from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';

if (!process.argv[2]) {
  console.error('usage: node capture.mjs OUT_DIR [fps | t,t,...]');
  process.exit(1);
}
const out = path.resolve(process.argv[2]), arg = process.argv[3] ?? '30';
const chrome = process.env.CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe';
if (!fs.existsSync(chrome)) {
  console.error(`Chrome not found at ${chrome}; set CHROME to its path`);
  process.exit(1);
}
fs.mkdirSync(out, {recursive: true});
// Frames left from a longer run would end up in the video.
for (const name of fs.readdirSync(out)) {
  if (/^f\d+\.png$/.test(name)) fs.unlinkSync(path.join(out, name));
}
const proc = spawn(chrome, ['--headless=new', '--remote-debugging-port=9377', '--no-first-run',
  '--allow-file-access-from-files', `--user-data-dir=${path.join(out, '.profile')}`,
  pathToFileURL(path.join(import.meta.dirname, 'scene.html')).href], {stdio: 'ignore'});
let ws;
try {
  let page;
  for (let i = 0; i < 300 && !page; i++) {
    await new Promise(r => setTimeout(r, 200));
    page = (await fetch('http://127.0.0.1:9377/json').then(r => r.json()).catch(() => []))
      .find(p => p.url.endsWith('scene.html'));
  }
  if (!page) throw new Error('Chrome did not open scene.html within 60 s');
  ws = new WebSocket(page.webSocketDebuggerUrl);
  const waiting = new Map();
  await new Promise(r => { ws.onopen = r; });
  ws.onmessage = e => { const m = JSON.parse(e.data); waiting.get(m.id)?.(m.result); };
  let id = 0;
  const run = async expression => {
    const r = await new Promise(ok => { waiting.set(++id, ok); ws.send(JSON.stringify({id,
      method: 'Runtime.evaluate', params: {expression, awaitPromise: true, returnByValue: true}})); });
    if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails.exception));
    return r.result.value;
  };
  const save = async (call, name) => fs.writeFileSync(path.join(out, name), Buffer.from(
    (await run(`${call}; ctx.canvas.toDataURL('image/png')`)).split(',')[1], 'base64'));
  while (await run('typeof draw') !== 'function') await new Promise(r => setTimeout(r, 100));
  await run('ready');
  const duration = await run('DURATION');
  const times = arg.includes(',') ? arg.split(',').map(Number)
    : [...Array(Math.round(duration * arg)).keys()].map(i => i / arg);
  for (const [i, t] of times.entries()) await save(`draw(${t})`, `f${String(i).padStart(4, '0')}.png`);
  await save('still()', 'still.png');
} finally {
  // Ask Chrome to quit, even after an error: killing it can orphan its helpers.
  if (ws?.readyState === WebSocket.OPEN) {
    const exited = new Promise(r => proc.on('exit', r));
    ws.send(JSON.stringify({id: 0, method: 'Browser.close'}));
    await Promise.race([exited, new Promise(r => setTimeout(r, 5000))]);
  }
  proc.kill();
}
