// GET -> recent stage.yml workflow runs: [{id, title, status, conclusion, created, updated, url}]
const L = require('./_lib');
module.exports = L.route(['GET'], async () => {
  let d;
  try { d = await L.gh('/actions/workflows/stage.yml/runs?per_page=12'); }
  catch (e) { if (e.gh === 404) return []; throw e; }
  return (d.workflow_runs || []).map(w => ({ id: w.id, title: w.display_title || w.name, status: w.status, conclusion: w.conclusion,
    created: w.created_at, updated: w.updated_at, url: w.html_url, event: w.event }));
});
