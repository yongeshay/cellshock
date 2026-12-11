// POST {id, stage, note, settings?} -> stage=render (new version, optional model settings), script (rewrite) or research (start over).
const L = require('./_lib');
const OK = ['research', 'script', 'render'];
module.exports = L.route(['POST'], async (req) => {
  const { id, stage, note = '', settings = null } = await L.body(req);
  L.runPath(id);
  if (!OK.includes(stage)) throw new L.HttpError(400, 'Can only redo: ' + OK.join(', '));
  await L.dispatch(stage, id, stage === 'render' ? { note, settings: settings || {} } : { note, redo: true });
  return { ok: true };
});
