// POST {id, version, scene, stars} -> runs/<id>/ratings.json[version][scene] = stars (0 clears). Only Studio writes this file.
const L = require('./_lib');
module.exports = L.route(['POST'], async (req) => {
  const { id, version, scene, stars } = await L.body(req);
  L.runPath(id);
  const s = Number(stars);
  if (!version || scene === undefined || !(s >= 0 && s <= 5)) throw new L.HttpError(400, 'Need version, scene and stars 0-5');
  const path = `runs/${id}/ratings.json`;
  for (let i = 0; i < 4; i++) {
    const f = await L.getFile(path);
    const r = f ? JSON.parse(f.text || '{}') : {};
    const v = (r[version] = r[version] || {});
    if (s === 0) delete v[scene]; else v[scene] = s;
    try { await L.putFile(path, JSON.stringify(r, null, 2) + '\n', f && f.sha, `studio: rate ${id} ${version} scene ${scene}`); return { ok: true, ratings: r }; }
    catch (e) { if (e.gh !== 409 && e.gh !== 422) throw e; }
  }
  throw new L.HttpError(409, 'Busy, try again');
});
