// POST {id, choice, note, edits?, park?} -> dispatches stage.yml stage=approve. edits: {"<sceneIndex>": "new line"}.
const L = require('./_lib');
module.exports = L.route(['POST'], async (req) => {
  const { id, choice = null, note = '', edits = null, park = false } = await L.body(req);
  L.runPath(id);
  if (!park && !choice) throw new L.HttpError(400, 'Pick a hook first');
  await L.dispatch('approve', id, park ? { park: true, note } : { choice, note, edits: edits || {} });
  return { ok: true };
});
