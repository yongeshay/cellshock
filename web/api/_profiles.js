// Pure profile logic (no I/O) so it can be unit-tested: validation, ids, duplicate, index updates.
const FIELDS = ['id', 'name', 'niche', 'audience', 'tagline', 'accent', 'rules', 'banned', 'voice', 'clip_threshold'];
const ID_RE = /^[a-z0-9][a-z0-9-]{0,40}$/;

function slug(name) {
  return String(name || '').toLowerCase().normalize('NFKD').replace(/[̀-ͯ]/g, '')
    .replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '').slice(0, 40) || 'profile';
}
function uniqueId(base, taken) {
  const set = new Set(taken); let id = slug(base), n = 2;
  while (set.has(id)) id = `${slug(base).slice(0, 36)}-${n++}`;
  return id;
}
const list = v => (Array.isArray(v) ? v : String(v || '').split(/\n+/)).map(s => String(s).trim()).filter(Boolean);

// A number strictly between 0 and 1 (a numeric string is converted); anything else is null = use the calibrated default.
function clipThreshold(v) {
  if (v === null || v === undefined || (typeof v === 'string' && !v.trim()) || typeof v === 'boolean') return null;
  const n = Number(v);
  return Number.isFinite(n) && n > 0 && n < 1 ? n : null;
}

// Clean a profile coming from the browser. Unknown keys from an existing profile (colors, bg, floor) are kept.
function clean(p, existing = {}) {
  if (!p || typeof p !== 'object') throw new Error('Send a profile object');
  const out = { ...existing };
  for (const k of FIELDS) if (p[k] !== undefined) out[k] = p[k];
  out.id = String(out.id || '');
  if (!ID_RE.test(out.id)) throw new Error('Profile id must be lowercase letters, numbers and dashes');
  out.name = String(out.name || '').trim(); if (!out.name) throw new Error('Profile needs a name');
  for (const k of ['niche', 'audience', 'tagline', 'voice']) out[k] = typeof out[k] === 'object' && out[k] ? out[k] : String(out[k] || '').trim();
  out.accent = /^#[0-9a-fA-F]{6}$/.test(out.accent || '') ? out.accent.toLowerCase() : '#5eead4';
  out.clip_threshold = clipThreshold(out.clip_threshold);
  out.rules = list(out.rules); out.banned = list(out.banned).map(s => s.toLowerCase());
  return out;
}
function duplicate(src, name, taken) {
  const copy = JSON.parse(JSON.stringify(src));
  copy.name = String(name || `${src.name} copy`).trim();
  copy.id = uniqueId(copy.name, taken);
  return copy;
}
function withEntry(index, p) {
  const idx = { default: index.default || p.id, profiles: [...(index.profiles || [])] };
  const i = idx.profiles.findIndex(e => e.id === p.id);
  const entry = { id: p.id, name: p.name };
  if (i >= 0) idx.profiles[i] = entry; else idx.profiles.push(entry);
  return idx;
}
function select(index, id) {
  if (!(index.profiles || []).some(e => e.id === id)) throw new Error(`No profile "${id}"`);
  return { ...index, default: id };
}
function withoutEntry(index, id) {
  return { ...index, profiles: (index.profiles || []).filter(e => e.id !== id) };
}
function renamed(index, id, name) {
  const n = String(name || '').trim(); if (!n) throw new Error('Profile needs a name');
  if (!(index.profiles || []).some(e => e.id === id)) throw new Error(`No profile "${id}"`);
  return { ...index, profiles: index.profiles.map(e => (e.id === id ? { ...e, name: n } : e)) };
}
// Why a profile cannot be deleted (null when it can).
function deleteBlocker(index, id) {
  const ps = index.profiles || [];
  if (!ps.some(e => e.id === id)) return `There is no profile "${id}".`;
  if (index.default === id) return 'That profile is the current default. Select another profile first, then delete this one.';
  if (ps.length <= 1) return 'That is the last profile, so it cannot be deleted.';
  return null;
}
module.exports = { clipThreshold, FIELDS, ID_RE, slug, uniqueId, clean, duplicate, withEntry, select, withoutEntry, renamed, deleteBlocker };
