// GET ?id=run-004 -> run.json with runs/<id>/ratings.json merged in as run.ratings
const L = require('./_lib');
module.exports = L.route(['GET'], async (req) => {
  const { id } = L.query(req);
  const [f, r] = await Promise.all([L.getFile(L.runPath(id)), L.getFile(`runs/${id}/ratings.json`)]);
  if (!f) throw new L.HttpError(404, `${id} not found yet`);
  const run = JSON.parse(f.text);
  try { run.ratings = r ? JSON.parse(r.text) : (run.ratings || {}); } catch { run.ratings = run.ratings || {}; }
  return run;
});
