// GET -> [{id, brand, topic, title, status, stage, updated, started}] newest first.
const L = require('./_lib');
const ORDER = ['research', 'format', 'brand', 'ideas', 'script', 'approval', 'render', 'qa', 'package'];
function summary(r) {
  const S = r.stages || {};
  const ids = ORDER.filter(k => S[k]).concat(Object.keys(S).filter(k => !ORDER.includes(k)));
  let status = 'queued', stage = null;
  for (const k of ids) { const st = S[k].status; if (['failed', 'waiting', 'working', 'parked', 'queued'].includes(st)) { status = st; stage = k; break; } }
  if (!stage && ids.length) {
    const CORE = ['research', 'ideas', 'script', 'approval', 'render', 'qa', 'package'];
    const next = CORE.find(k => !S[k]);
    if (!next) { stage = ids[ids.length - 1]; status = 'done'; }
    else if (next === 'approval' && S.script) { stage = 'approval'; status = 'waiting'; }
    else { stage = next; status = 'working'; }
  }
  if (status === 'waiting' && stage !== 'approval') status = 'pending';
  const times = [r.started, ...(r.events || []).map(e => e.t)].filter(Boolean).sort();
  const o = k => (S[k] && S[k].output) || {};
  return { id: r.id, brand: r.brand, profileId: r.profileId || null, floor: r.floor, topic: r.topic || null,
    title: o('package').title || o('script').title || (o('research').picked || {}).title || r.topic || null,
    status, stage, started: r.started, updated: times[times.length - 1] || r.started,
    need: status === 'waiting' && stage === 'approval', ...factory(r) };
}

// Factory view: which conveyor station the run sits at, plus thumbnails and recent events, so one request draws the belt.
const STATIONS = ['research', 'ideas', 'script', 'approval', 'art', 'render', 'qa', 'package'];
const OPEN = ['working', 'waiting', 'failed', 'parked', 'queued'];
function factory(r) {
  const S = r.stages || {}; const o = k => (S[k] && S[k].output) || {}; const ren = o('render');
  const pend = ren.pending || null;
  const statusOf = k => {
    if (k === 'art') {   // art + voice: the render stage while it waits on Kaggle; done once art exists or render moved on
      if (S.render && S.render.status !== 'done' && pend) return S.render.status === 'failed' ? 'failed' : 'waiting';
      if ((ren.art || []).length || (ren.thumbs || []).length || (S.render && ['done', 'working', 'failed'].includes(S.render.status))) return 'done';
      return S.render ? 'queued' : null;
    }
    if (k === 'render' && pend && S.render && S.render.status !== 'done') return 'queued';
    if (k === 'approval' && !S.approval && S.script && ['done', 'approved'].includes(S.script.status)) return 'waiting';
    return S[k] ? (S[k].status || 'working') : null;
  };
  let station = null, stageStatus = null;
  for (const k of STATIONS) { const x = statusOf(k); if (x && OPEN.includes(x)) { station = k; stageStatus = x; break; } }
  if (!station) {
    const next = STATIONS.find(k => !['done', 'approved'].includes(statusOf(k)));
    if (next) { station = next; stageStatus = statusOf(next) || 'queued'; } else { station = 'done'; stageStatus = 'done'; }
  }
  if (stageStatus === 'waiting' && station === 'art') stageStatus = 'kaggle';
  const progress = STATIONS.filter(k => ['done', 'approved'].includes(statusOf(k))).length;
  const versions = ren.versions || [];
  const lastDone = [...versions].reverse().find(v => v.file && v.status !== 'working');
  const ev = r.events || [];
  return {
    station, stageStatus, progress, total: STATIONS.length,
    poster: ren.poster || (lastDone && lastDone.poster) || null,
    thumb: (ren.thumbs || [])[0] || null, art0: (ren.art || [])[0] || null,
    latestFile: (lastDone && lastDone.file) || ren.file || null,
    pendingSince: pend ? (pend.since || null) : null,
    lastEvent: ev[ev.length - 1] || null,
    needs: (ev.length && ev[ev.length - 1].need) || (stageStatus === 'waiting' && station === 'approval' ? 'you' : null),
    events: ev.slice(-8),
  };
}
module.exports = L.route(['GET'], async () => {
  const dirs = (await L.listDir('runs')).filter(d => d.type === 'dir' && !d.name.startsWith('_') && /^run-\d+$/.test(d.name))
    .sort((a, b) => b.name.localeCompare(a.name, undefined, { numeric: true })).slice(0, 40);
  const runs = await Promise.all(dirs.map(async d => {
    try { const f = await L.getFile(`runs/${d.name}/run.json`); return f ? summary(JSON.parse(f.text)) : null; } catch { return null; }
  }));
  return runs.filter(Boolean);
});
module.exports.summary = summary;
