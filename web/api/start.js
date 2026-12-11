// POST {topic?, settings?, profileId?} -> picks the next run id and dispatches stage.yml stage=research. (Studio never writes run.json.)
// No profileId: the default profile from profiles/index.json.
const L = require('./_lib');
module.exports = L.route(['POST'], async (req) => {
  const { topic = '', settings = null, profileId = null } = await L.body(req);
  const idxFile = await L.getFile('profiles/index.json');
  const index = idxFile ? JSON.parse(idxFile.text) : { default: 'cellshock', profiles: [] };
  const pid = profileId && (index.profiles || []).some(e => e.id === profileId) ? profileId : (index.default || 'cellshock');
  const dirs = (await L.listDir('runs')).filter(d => d.type === 'dir' && /^run-\d+$/.test(d.name));
  const n = Math.max(0, ...dirs.map(d => +d.name.split('-')[1])) + 1;
  const id = 'run-' + String(n).padStart(3, '0');
  await L.dispatch('research', id, { topic: String(topic).slice(0, 2000) || null, settings, profileId: pid });
  return { id, profileId: pid };
});
