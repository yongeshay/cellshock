// POST {id?} -> dispatches stage.yml stage=poll ("Check Kaggle now").
const L = require('./_lib');
module.exports = L.route(['POST'], async (req) => {
  const { id = '' } = await L.body(req);
  if (id) L.runPath(id);
  await L.dispatch('poll', id || 'all', {});
  return { ok: true };
});
