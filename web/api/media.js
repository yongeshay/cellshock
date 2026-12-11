// GET ?run=run-004&name=run-004-v1.mp4 (or ?tag=) -> 302 to a short-lived signed download URL for a private release asset.
// (Vercel functions cannot stream big files, so the browser is redirected to GitHub's storage.)
const L = require('./_lib');
module.exports = L.route(['GET'], async (req, res) => {
  const q = L.query(req); const tag = q.run || q.tag, name = q.name;
  if (!/^[\w.-]+$/.test(tag || '') || !/^[\w.-]+$/.test(name || '')) throw new L.HttpError(400, 'Need run and name');
  const rel = await L.gh(`/releases/tags/${encodeURIComponent(tag)}`);
  const asset = (rel.assets || []).find(a => a.name === name);
  if (!asset) throw new L.HttpError(404, `${name} is not in release ${tag}`);
  const r = await L.gh(asset.url, { raw: true, redirect: 'manual', headers: { Accept: 'application/octet-stream' } });
  const loc = r.headers.get('location');
  if (!loc) throw new L.HttpError(502, 'GitHub did not give a download link');
  res.statusCode = 302; res.setHeader('Location', loc); res.setHeader('Cache-Control', 'private, max-age=240'); res.end();
});
