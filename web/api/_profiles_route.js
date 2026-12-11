// Profile handlers, served through /api/settings (Vercel Hobby allows 12 functions; this keeps the count at 12).
// GET /api/settings?kind=profiles -> {default, profiles:[full profile]}.
// POST /api/settings {action:'create', profile} | {action:'duplicate', from, name} | {action:'save', profile} | {action:'select', id} | {action:'rename', id, name} | {action:'delete', id}
// create/duplicate write the index entry first, then the profile file; a failed file write rolls the index back.
// Profiles live in profiles/<id>.json; profiles/index.json lists them and names the default (used by new runs).
const L = require('./_lib');
const P = require('./_profiles');

async function readIndex() {
  const f = await L.getFile('profiles/index.json');
  return { index: f ? JSON.parse(f.text) : { default: 'cellshock', profiles: [] }, sha: f && f.sha, text: f && f.text };
}
async function readProfile(id) {
  if (!P.ID_RE.test(id)) throw new L.HttpError(400, 'Bad profile id');
  const f = await L.getFile(`profiles/${id}.json`);
  return f ? { data: JSON.parse(f.text), sha: f.sha } : null;
}
const json = o => JSON.stringify(o, null, 2) + '\n';
// Put the index back to its original text (its sha changed after our first write, so re-read it) and rethrow the original error.
async function restoreIndex(origText, origIndex, err) {
  try { const f = await L.getFile('profiles/index.json'); await L.putFile('profiles/index.json', origText || json(origIndex), f && f.sha, 'studio: undo profile list change'); } catch {}
  throw err;
}

module.exports = async (req) => {
  const { index, sha, text: indexText } = await readIndex();
  if (req.method === 'GET') {
    const profiles = [];
    for (const e of index.profiles || []) { const p = await readProfile(e.id); if (p) profiles.push(p.data); }
    return { default: index.default, profiles };
  }
  const b = await L.body(req);
  const taken = (index.profiles || []).map(e => e.id);
  let p, prevSha = null, prevData = null, idx = null, del = null;
  try {
    if (b.action === 'select') {
      const idx = P.select(index, b.id);
      await L.putFile('profiles/index.json', json(idx), sha, `studio: use profile ${b.id}`);
      return { ok: true, default: idx.default };
    }
    if (b.action === 'create') {
      const src = b.profile || {};
      p = P.clean({ ...src, id: P.uniqueId(src.id || src.name, taken) });
    } else if (b.action === 'duplicate') {
      const src = await readProfile(String(b.from || ''));
      if (!src) throw new Error(`No profile "${b.from}"`);
      p = P.clean(P.duplicate(src.data, b.name, taken), {});
    } else if (b.action === 'save') {
      const cur = await readProfile(String((b.profile || {}).id || ''));
      if (!cur) throw new Error('That profile does not exist; create it first');
      p = P.clean(b.profile, cur.data); prevSha = cur.sha;
    } else if (b.action === 'rename') {
      const id = String(b.id || ''); idx = P.renamed(index, id, b.name);
      const cur = await readProfile(id); if (!cur) throw new Error(`No profile "${id}"`);
      prevData = cur.data; p = { ...cur.data, name: String(b.name).trim() }; prevSha = cur.sha;
    } else if (b.action === 'delete') {
      const id = String(b.id || ''); const why = P.deleteBlocker(index, id); if (why) throw new Error(why);
      del = { id, cur: await readProfile(id), idx: P.withoutEntry(index, id) };
    } else throw new Error('Unknown action');
  } catch (e) { if (e instanceof L.HttpError) throw e; throw new L.HttpError(400, e.message); }
  if (del) {   // index entry first, then the file; restore the entry if the file delete fails
    await L.putFile('profiles/index.json', json(del.idx), sha, `studio: remove profile ${del.id} from list`);
    if (del.cur) {
      try { await L.deleteFile(`profiles/${del.id}.json`, del.cur.sha, `studio: delete profile ${del.id}`); }
      catch (e) { await restoreIndex(indexText, index, e); }
    }
    return { ok: true, default: del.idx.default };
  }
  if (b.action === 'rename') {   // profile file first, then the index; restore the file if the index write fails
    await L.putFile(`profiles/${p.id}.json`, json(p), prevSha, `studio: rename profile ${p.id}`);
    try { await L.putFile('profiles/index.json', json(idx), sha, `studio: rename profile ${p.id} in list`); }
    catch (e) {
      try { const f = await readProfile(p.id); await L.putFile(`profiles/${p.id}.json`, json(prevData), f && f.sha, `studio: undo rename ${p.id}`); } catch {}
      throw e;
    }
    return { ok: true, profile: p, default: index.default };
  }
  idx = P.withEntry(index, p);
  const listed = JSON.stringify(idx) !== JSON.stringify(index);
  if (b.action === 'save') {
    await L.putFile(`profiles/${p.id}.json`, json(p), prevSha, `studio: save profile ${p.id}`);
    if (listed) await L.putFile('profiles/index.json', json(idx), sha, `studio: list profile ${p.id}`);
    return { ok: true, profile: p, default: idx.default };
  }
  if (listed) await L.putFile('profiles/index.json', json(idx), sha, `studio: list profile ${p.id}`);
  try { await L.putFile(`profiles/${p.id}.json`, json(p), null, `studio: ${b.action} profile ${p.id}`); }
  catch (e) { if (listed) await restoreIndex(indexText, index, e); throw e; }
  return { ok: true, profile: p, default: idx.default };
};
