// GET -> {data, yaml}. PUT {data} (merged into studio.yaml, comments kept) or {yaml} (raw replace).
// Profiles: GET ?kind=profiles and POST {action, ...} are handled by _profiles_route.js.
const L = require('./_lib');
const profiles = require('./_profiles_route');
module.exports = L.route(['GET', 'PUT', 'POST'], async (req) => {
  if (req.method === 'POST' || (req.method === 'GET' && L.query(req).kind === 'profiles')) return profiles(req);
  const f = await L.getFile('studio.yaml');
  if (req.method === 'GET') {
    if (!f) return { data: {}, yaml: '' };
    return { data: L.parseYaml(f.text), yaml: f.text };
  }
  const b = await L.body(req);
  let text;
  if (typeof b.yaml === 'string') { text = b.yaml; L.parseYaml(text); }
  else if (b.data && typeof b.data === 'object') text = L.patchYaml(f ? f.text : '', b.data);
  else throw new L.HttpError(400, 'Send {data} or {yaml}');
  await L.putFile('studio.yaml', text, f && f.sha, 'studio: update settings');
  return { ok: true, data: L.parseYaml(text), yaml: text };
});
