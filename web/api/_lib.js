// Shared helpers for the Studio API: auth cookie, GitHub REST calls, tiny YAML, JSON replies.
// No npm dependencies: Node 18+ global fetch + crypto.
const crypto = require('crypto');

const REPO = () => process.env.GITHUB_REPO || 'yongeshay/cellshock';
const BRANCH = () => process.env.GITHUB_BRANCH || 'main';
const GH = 'https://api.github.com';

// ---------- replies ----------
function send(res, code, obj) {
  res.statusCode = code;
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store');
  res.end(JSON.stringify(obj));
}
class HttpError extends Error { constructor(code, msg) { super(msg); this.code = code; } }

async function body(req) {
  if (req.body !== undefined && req.body !== null) {
    if (typeof req.body === 'string') { try { return JSON.parse(req.body || '{}'); } catch { throw new HttpError(400, 'Body must be JSON'); } }
    if (Buffer.isBuffer(req.body)) { try { return JSON.parse(req.body.toString() || '{}'); } catch { throw new HttpError(400, 'Body must be JSON'); } }
    return req.body;
  }
  const chunks = []; for await (const c of req) chunks.push(c);
  const s = Buffer.concat(chunks).toString();
  try { return s ? JSON.parse(s) : {}; } catch { throw new HttpError(400, 'Body must be JSON'); }
}
function query(req) {
  if (req.query) return req.query;
  return Object.fromEntries(new URL(req.url, 'http://x').searchParams);
}

// ---------- auth: HMAC-signed cookie "studio=<expiry>.<sig>" ----------
const COOKIE = 'studio';
function secret() {
  const p = process.env.STUDIO_PASSWORD;
  if (!p) throw new HttpError(500, 'STUDIO_PASSWORD is not set in Vercel');
  return crypto.createHash('sha256').update('cellshock-studio:' + p).digest();
}
const sig = v => crypto.createHmac('sha256', secret()).update(v).digest('base64url');
function makeCookie() {
  const exp = String(Date.now() + 30 * 864e5);
  return `${COOKIE}=${exp}.${sig(exp)}; Path=/; HttpOnly; Secure; SameSite=Lax; Max-Age=${30 * 86400}`;
}
function authed(req) {
  const m = (req.headers.cookie || '').match(/(?:^|;\s*)studio=([^;]+)/);
  if (!m) return false;
  const [exp, s] = m[1].split('.');
  if (!exp || !s || +exp < Date.now()) return false;
  const a = Buffer.from(sig(exp)), b = Buffer.from(s);
  return a.length === b.length && crypto.timingSafeEqual(a, b);
}
function checkPassword(p) {
  const want = Buffer.from(crypto.createHash('sha256').update(String(process.env.STUDIO_PASSWORD || '')).digest());
  const got = Buffer.from(crypto.createHash('sha256').update(String(p || '')).digest());
  return !!process.env.STUDIO_PASSWORD && crypto.timingSafeEqual(want, got);
}

// Wrap a route: method check, auth, JSON errors.
function route(methods, fn, { open = false } = {}) {
  return async (req, res) => {
    try {
      if (!methods.includes(req.method)) throw new HttpError(405, 'Use ' + methods.join(' or '));
      if (!open && !authed(req)) throw new HttpError(401, 'Please log in');
      const out = await fn(req, res);
      if (out !== undefined && !res.writableEnded) send(res, 200, out);
    } catch (e) {
      const code = e.code && Number.isInteger(e.code) ? e.code : 500;
      if (!res.writableEnded) send(res, code, { error: e.message || String(e) });
    }
  };
}

// ---------- GitHub ----------
async function gh(path, opts = {}) {
  const token = process.env.GITHUB_TOKEN;
  if (!token) throw new HttpError(500, 'GITHUB_TOKEN is not set in Vercel');
  const url = path.startsWith('http') ? path : `${GH}/repos/${REPO()}${path}`;
  const r = await fetch(url, {
    ...opts,
    headers: { Authorization: `Bearer ${token}`, Accept: 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28',
      'User-Agent': 'cellshock-studio', ...(opts.body ? { 'Content-Type': 'application/json' } : {}), ...(opts.headers || {}) },
  });
  if (opts.raw) return r;
  if (r.status === 204) return null;
  const text = await r.text();
  let data; try { data = text ? JSON.parse(text) : null; } catch { data = text; }
  if (!r.ok) { const e = new HttpError(r.status === 404 ? 404 : 502, `GitHub ${r.status}: ${(data && data.message) || text}`); e.gh = r.status; throw e; }
  return data;
}
const enc = p => p.split('/').map(encodeURIComponent).join('/');

async function getFile(path) {
  try {
    const d = await gh(`/contents/${enc(path)}?ref=${BRANCH()}`);
    return { text: Buffer.from(d.content || '', 'base64').toString('utf8'), sha: d.sha };
  } catch (e) { if (e.gh === 404) return null; throw e; }
}
async function putFile(path, text, sha, message) {
  return gh(`/contents/${enc(path)}`, { method: 'PUT', body: JSON.stringify({
    message, branch: BRANCH(), content: Buffer.from(text, 'utf8').toString('base64'), ...(sha ? { sha } : {}),
    committer: { name: 'Studio', email: 'studio@users.noreply.github.com' } }) });
}
async function deleteFile(path, sha, message) {
  return gh(`/contents/${enc(path)}`, { method: 'DELETE', body: JSON.stringify({
    message, branch: BRANCH(), sha, committer: { name: 'Studio', email: 'studio@users.noreply.github.com' } }) });
}
async function listDir(path) {
  try { return await gh(`/contents/${enc(path)}?ref=${BRANCH()}`); }
  catch (e) { if (e.gh === 404) return []; throw e; }
}
// Read-modify-write a JSON file, retrying if someone else (the workflow bot) committed in between.
async function updateJson(path, mutate, message) {
  for (let i = 0; i < 4; i++) {
    const f = await getFile(path);
    if (!f) throw new HttpError(404, `${path} not found`);
    const data = JSON.parse(f.text);
    const keep = await mutate(data);
    try { await putFile(path, JSON.stringify(data, null, 2) + '\n', f.sha, message); return keep === undefined ? data : keep; }
    catch (e) { if (e.gh !== 409 && e.gh !== 422) throw e; }
  }
  throw new HttpError(409, 'The run was busy being updated. Try again in a moment.');
}
async function dispatch(stage, run_id, params = {}) {
  await gh(`/actions/workflows/stage.yml/dispatches`, { method: 'POST', body: JSON.stringify({
    ref: BRANCH(), inputs: { run_id, stage, params: JSON.stringify(params) } }) });
}
const runPath = id => {
  if (!/^run-\d{3,}$/.test(id || '')) throw new HttpError(400, 'Bad run id');
  return `runs/${id}/run.json`;
};
const now = () => new Date().toISOString();

// ---------- tiny YAML (the subset studio.yaml uses) ----------
function stripComment(s) {
  let q = null;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    if (q) { if (c === q) q = null; } else if (c === '"' || c === "'") q = c;
    else if (c === '#' && (i === 0 || /\s/.test(s[i - 1]))) return s.slice(0, i);
  }
  return s;
}
function scalar(v) {
  v = v.trim();
  if (v === '') return null;
  if (v[0] === '{' || v[0] === '[') return flow(v);
  if ((v[0] === '"' && v.endsWith('"'))) { try { return JSON.parse(v); } catch { return v.slice(1, -1); } }
  if (v[0] === "'" && v.endsWith("'")) return v.slice(1, -1).replace(/''/g, "'");
  if (/^(true|false)$/i.test(v)) return /^true$/i.test(v);
  if (/^(null|~)$/i.test(v)) return null;
  if (/^-?\d+(\.\d+)?$/.test(v)) return Number(v);
  return v;
}
function flow(s) { // {a: "b", c: [1, 2]} -> object
  let i = 0;
  const ws = () => { while (/\s/.test(s[i])) i++; };
  function val() {
    ws();
    if (s[i] === '{') { i++; const o = {}; ws(); if (s[i] === '}') { i++; return o; }
      for (;;) { ws(); const k = token(':'); i++; o[k] = val(); ws(); if (s[i] === ',') { i++; continue; } if (s[i] === '}') { i++; return o; } throw new Error('bad flow map'); } }
    if (s[i] === '[') { i++; const a = []; ws(); if (s[i] === ']') { i++; return a; }
      for (;;) { a.push(val()); ws(); if (s[i] === ',') { i++; continue; } if (s[i] === ']') { i++; return a; } throw new Error('bad flow list'); } }
    return scalar(token(',]}'));
  }
  function token(stops) {
    ws(); let start = i, q = null;
    if (s[i] === '"' || s[i] === "'") { q = s[i++]; while (i < s.length && s[i] !== q) { if (s[i] === '\\') i++; i++; } i++; return scalar(s.slice(start, i)); }
    while (i < s.length && !stops.includes(s[i])) i++;
    return s.slice(start, i).trim();
  }
  return val();
}
function parseYaml(text) {
  const root = {}; const stack = [{ indent: -1, obj: root }];
  const lines = text.split(/\r?\n/);
  for (let n = 0; n < lines.length; n++) {
    const raw = stripComment(lines[n]); if (!raw.trim()) continue;
    const indent = raw.match(/^ */)[0].length; const line = raw.trim();
    while (stack.length > 1 && indent <= stack[stack.length - 1].indent) stack.pop();
    const parent = stack[stack.length - 1];
    if (line.startsWith('- ')) { // block list item (scalars only)
      if (!Array.isArray(parent.obj)) continue;
      parent.obj.push(scalar(line.slice(2))); continue;
    }
    const m = line.match(/^("[^"]*"|'[^']*'|[^:]+):(\s+(.*))?$/); if (!m) continue;
    const key = scalar(m[1]) + '';
    const rest = (m[3] || '').trim();
    if (rest === '' ) { // nested map or block list: peek
      const next = lines.slice(n + 1).map(stripComment).find(l => l.trim());
      const child = next && next.trim().startsWith('- ') ? [] : {};
      parent.obj[key] = child; stack.push({ indent, obj: child });
    } else parent.obj[key] = scalar(rest);
  }
  return root;
}
// Scalars/flow values written as JSON (valid YAML), keeping strings unquoted when safe.
function yamlValue(v) {
  if (v === null || v === undefined) return 'null';
  if (typeof v === 'boolean' || typeof v === 'number') return String(v);
  if (typeof v === 'string') return /^[A-Za-z0-9_.\/-][A-Za-z0-9 _.,\/()'-]*$/.test(v) && !/^(true|false|null|-?\d+(\.\d+)?)$/i.test(v) && !/\s$/.test(v) ? v : JSON.stringify(v);
  if (Array.isArray(v)) return '[' + v.map(yamlValue).join(', ') + ']';
  return '{' + Object.entries(v).map(([k, x]) => `${k}: ${yamlValue(x)}`).join(', ') + '}';
}
// Update studio.yaml in place: keeps comments and order, rewrites changed leaves, appends new keys.
function patchYaml(text, data) {
  const lines = text.split(/\r?\n/);
  const seen = new Set(); const sections = new Set();
  const isObj = v => v && typeof v === 'object' && !Array.isArray(v);
  const get = (path) => path.reduce((o, k) => (o == null ? undefined : o[k]), data);
  const stack = []; // [{indent, key}]
  const sectionEnd = {}; // path -> last line index within it
  for (let n = 0; n < lines.length; n++) {
    const raw = lines[n]; const body = stripComment(raw); if (!body.trim()) continue;
    const indent = body.match(/^ */)[0].length;
    const m = body.trim().match(/^("[^"]*"|'[^']*'|[^:]+):(\s+(.*))?$/); if (!m) continue;
    while (stack.length && indent <= stack[stack.length - 1].indent) stack.pop();
    const key = String(scalar(m[1])); const path = [...stack.map(s => s.key), key]; const pk = path.join('.');
    stack.slice(0).forEach((_, i) => { sectionEnd[stack.slice(0, i + 1).map(s => s.key).join('.')] = n; });
    const rest = (m[3] || '').trim();
    if (rest === '') { stack.push({ indent, key }); sectionEnd[pk] = n; seen.add(pk); sections.add(pk); continue; }
    seen.add(pk);
    const v = get(path);
    if (v === undefined) continue;
    const comment = raw.slice(body.length);
    const pad = rest ? body.slice(0, body.length - body.trimStart().length) : '';
    const old = scalar(rest);
    if (JSON.stringify(old) !== JSON.stringify(v)) {
      const val = yamlValue(v); const cm = comment.trim() ? '    ' + comment.trim() : '';
      lines[n] = `${pad}${body.trim().slice(0, body.trim().indexOf(':'))}: ${val}${cm}`;
    }
  }
  // append keys that were not in the file
  const inserts = [];
  (function walk(obj, path, depth) {
    for (const [k, v] of Object.entries(obj || {})) {
      const p = [...path, k], pk = p.join('.');
      if (seen.has(pk)) { if (isObj(v) && sections.has(pk)) walk(v, p, depth + 1); continue; }
      const block = [];
      (function emit(key, val, d) {
        if (isObj(val) && Object.keys(val).length) { block.push(`${'  '.repeat(d)}${key}:`); for (const [kk, vv] of Object.entries(val)) emit(kk, vv, d + 1); }
        else block.push(`${'  '.repeat(d)}${key}: ${yamlValue(val)}`);
      })(k, v, depth);
      const at = path.length ? sectionEnd[path.join('.')] : lines.length - 1;
      inserts.push({ at: at === undefined ? lines.length - 1 : at, block });
    }
  })(data, [], 0);
  inserts.sort((a, b) => b.at - a.at).forEach(({ at, block }) => lines.splice(at + 1, 0, ...block));
  return lines.join('\n').replace(/\n*$/, '\n');
}

module.exports = { send, body, query, route, HttpError, makeCookie, authed, checkPassword, gh, getFile, putFile, deleteFile, listDir,
  updateJson, dispatch, runPath, now, parseYaml, patchYaml, REPO, BRANCH };
