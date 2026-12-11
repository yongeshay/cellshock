// Unit tests for the Studio's profile logic. Run: node --test tests/
const test = require('node:test');
const assert = require('node:assert');
const P = require('../web/api/_profiles');

test('slug and unique ids', () => {
  assert.strictEqual(P.slug('Test Dental!'), 'test-dental');
  assert.strictEqual(P.uniqueId('Test Dental', ['test-dental']), 'test-dental-2');
  assert.strictEqual(P.slug('***'), 'profile');
});
test('clean validates and normalises', () => {
  const p = P.clean({ id: 'test-dental', name: ' Test Dental ', accent: '#E11D48', rules: 'a\n\nb', banned: ['Painless'] });
  assert.deepStrictEqual([p.name, p.accent, p.rules, p.banned], ['Test Dental', '#e11d48', ['a', 'b'], ['painless']]);
  assert.throws(() => P.clean({ id: '../x', name: 'x' }));
  assert.throws(() => P.clean({ id: 'x', name: '' }));
  assert.strictEqual(P.clean({ id: 'x', name: 'x', accent: 'red' }).accent, '#5eead4');
});
test('clean keeps extra keys of an existing profile', () => {
  assert.deepStrictEqual(P.clean({ id: 'c', name: 'C' }, { colors: { teal: '#000000' } }).colors, { teal: '#000000' });
});
test('duplicate gets a fresh id and keeps content', () => {
  const d = P.duplicate({ id: 'cellshock', name: 'Cell', rules: ['r'] }, 'Cell copy', ['cellshock']);
  assert.deepStrictEqual([d.id, d.name, d.rules], ['cell-copy', 'Cell copy', ['r']]);
});
test('index entry and select', () => {
  const idx = P.withEntry({ default: 'cellshock', profiles: [{ id: 'cellshock', name: 'C' }] }, { id: 'test-dental', name: 'Test Dental' });
  assert.strictEqual(idx.profiles.length, 2);
  assert.strictEqual(P.select(idx, 'test-dental').default, 'test-dental');
  assert.throws(() => P.select(idx, 'nope'));
});

// The /api/settings profile route against an in-memory GitHub (no network).
test('route: create Test Dental, select it, start uses it', async () => {
  const path = require('path'); const libPath = path.join(__dirname, '../web/api/_lib.js');
  const real = require(libPath); const files = {
    'profiles/index.json': JSON.stringify({ default: 'cellshock', profiles: [{ id: 'cellshock', name: 'C' }] }),
    'profiles/cellshock.json': JSON.stringify({ id: 'cellshock', name: 'C', tagline: 't', accent: '#5eead4', rules: [], banned: [] }) };
  let dispatched = null;
  require.cache[libPath].exports = { ...real,
    getFile: async p => files[p] ? { text: files[p], sha: 'x' } : null,
    putFile: async (p, text) => { files[p] = text; },
    listDir: async () => [], dispatch: async (stage, id, params) => { dispatched = { stage, id, params }; },
    body: async req => req.body, query: req => req.query || {},
    route: (m, fn) => fn };
  for (const m of ['_profiles_route', 'settings', 'start']) delete require.cache[require.resolve(`../web/api/${m}`)];
  const settings = require('../web/api/settings'); const start = require('../web/api/start');
  const made = await settings({ method: 'POST', body: { action: 'create', profile: { name: 'Test Dental', tagline: 'your smile, explained', accent: '#e11d48', rules: ['Never give medical advice.'] } } });
  assert.strictEqual(made.profile.id, 'test-dental');
  await settings({ method: 'POST', body: { action: 'select', id: 'test-dental' } });
  const list = await settings({ method: 'GET', query: { kind: 'profiles' } });
  assert.strictEqual(list.default, 'test-dental');
  assert.deepStrictEqual(list.profiles.map(p => p.id), ['cellshock', 'test-dental']);
  const dup = await settings({ method: 'POST', body: { action: 'duplicate', from: 'test-dental', name: 'Test Dental' } });
  assert.strictEqual(dup.profile.id, 'test-dental-2');
  const r = await start({ method: 'POST', body: {} });
  assert.strictEqual(dispatched.params.profileId, 'test-dental'); assert.strictEqual(r.profileId, 'test-dental');
  await start({ method: 'POST', body: { profileId: 'nope' } });
  assert.strictEqual(dispatched.params.profileId, 'test-dental');   // unknown id falls back to the default
  require.cache[libPath].exports = real;
});

test('pure helpers: withoutEntry, renamed, deleteBlocker', () => {
  const idx = { default: 'a', profiles: [{ id: 'a', name: 'A' }, { id: 'b', name: 'B' }] };
  assert.deepStrictEqual(P.withoutEntry(idx, 'b'), { default: 'a', profiles: [{ id: 'a', name: 'A' }] });
  assert.strictEqual(idx.profiles.length, 2);   // input not mutated
  assert.deepStrictEqual(P.renamed(idx, 'b', ' Bee ').profiles[1], { id: 'b', name: 'Bee' });
  assert.throws(() => P.renamed(idx, 'b', '  '));
  assert.throws(() => P.renamed(idx, 'zz', 'x'));
  assert.strictEqual(P.deleteBlocker(idx, 'b'), null);
  assert.match(P.deleteBlocker(idx, 'a'), /default/);
  assert.match(P.deleteBlocker(idx, 'zz'), /no profile/i);
  assert.match(P.deleteBlocker({ default: 'x', profiles: [{ id: 'a', name: 'A' }] }, 'a'), /last profile/);
});

// Versioned in-memory GitHub: every write bumps the sha and a stale sha is rejected, like the real API.
function memGithub(initial, hooks = {}) {
  const path = require('path'); const libPath = path.join(__dirname, '../web/api/_lib.js');
  const real = require(libPath); const files = {}; const ver = {}; const log = [];
  for (const [k, v] of Object.entries(initial)) { files[k] = v; ver[k] = 1; }
  const stale = (p, sha) => { if (files[p] !== undefined && sha !== `s${ver[p]}`) { const e = new Error('sha mismatch'); e.gh = 409; throw e; } };
  require.cache[libPath].exports = { ...real,
    getFile: async p => files[p] !== undefined ? { text: files[p], sha: `s${ver[p]}` } : null,
    putFile: async (p, text, sha) => { if (hooks.failPut && hooks.failPut(p, text)) throw new Error('GitHub 502: boom');
      if (files[p] !== undefined) stale(p, sha); files[p] = text; ver[p] = (ver[p] || 0) + 1; log.push(['put', p]); },
    deleteFile: async (p, sha) => { if (hooks.failDelete && hooks.failDelete(p)) throw new Error('GitHub 502: boom');
      stale(p, sha); delete files[p]; log.push(['del', p]); },
    listDir: async () => [], dispatch: async () => {}, body: async req => req.body, query: req => req.query || {}, route: (m, fn) => fn };
  for (const m of ['_profiles_route', 'settings']) delete require.cache[require.resolve(`../web/api/${m}`)];
  return { files, log, settings: require('../web/api/settings'), restore: () => { require.cache[libPath].exports = real; } };
}
const seed = () => ({
  'profiles/index.json': JSON.stringify({ default: 'cellshock', profiles: [{ id: 'cellshock', name: 'C' }] }, null, 2) + '\n',
  'profiles/cellshock.json': JSON.stringify({ id: 'cellshock', name: 'C', accent: '#5eead4', rules: [], banned: [] }) });
const post = (g, body) => g.settings({ method: 'POST', body });
const ids = g => JSON.parse(g.files['profiles/index.json']).profiles.map(e => e.id);

for (const action of ['create', 'duplicate']) {
  test(`route: ${action} writes the index first and rolls it back when the profile file write fails`, async () => {
    const g = memGithub(seed(), { failPut: p => p === 'profiles/new-one.json' });
    try {
      const before = g.files['profiles/index.json'];
      const body = action === 'create' ? { action, profile: { name: 'New One' } } : { action, from: 'cellshock', name: 'New One' };
      await assert.rejects(post(g, body), /boom/);
      assert.strictEqual(g.files['profiles/index.json'], before);   // exactly as it was
      assert.deepStrictEqual(ids(g), ['cellshock']);
      assert.strictEqual(g.files['profiles/new-one.json'], undefined);
      assert.deepStrictEqual(g.log.map(x => x.join(' ')), ['put profiles/index.json', 'put profiles/index.json']);   // listed, then undone
    } finally { g.restore(); }
  });
}
test('route: create success writes index before the file', async () => {
  const g = memGithub(seed());
  try {
    const r = await post(g, { action: 'create', profile: { name: 'New One' } });
    assert.strictEqual(r.profile.id, 'new-one');
    assert.deepStrictEqual(g.log.map(x => x[1]), ['profiles/index.json', 'profiles/new-one.json']);
    assert.deepStrictEqual(ids(g), ['cellshock', 'new-one']);
  } finally { g.restore(); }
});
test('route: delete refuses default, last and unknown; deletes others', async () => {
  const g = memGithub(seed());
  try {
    await post(g, { action: 'create', profile: { name: 'Two' } });
    for (const id of ['cellshock', 'nope', '../x']) await assert.rejects(post(g, { action: 'delete', id }), e => e.code === 400 && /\S/.test(e.message));
    const r = await post(g, { action: 'delete', id: 'two' });
    assert.strictEqual(r.ok, true); assert.deepStrictEqual(ids(g), ['cellshock']); assert.strictEqual(g.files['profiles/two.json'], undefined);
    await assert.rejects(post(g, { action: 'delete', id: 'cellshock' }), e => e.code === 400);   // last (and default)
    const g2 = memGithub({ ...seed(), 'profiles/index.json': JSON.stringify({ default: 'x', profiles: [{ id: 'cellshock', name: 'C' }] }) });
    await assert.rejects(post(g2, { action: 'delete', id: 'cellshock' }), e => e.code === 400 && /last/.test(e.message));
  } finally { g.restore(); }
});
test('route: delete restores the index entry when the file delete fails', async () => {
  const g = memGithub(seed(), { failDelete: () => true });
  try {
    await post(g, { action: 'create', profile: { name: 'Two' } });
    const before = g.files['profiles/index.json'];
    await assert.rejects(post(g, { action: 'delete', id: 'two' }), /boom/);
    assert.strictEqual(g.files['profiles/index.json'], before);
    assert.ok(g.files['profiles/two.json']);
  } finally { g.restore(); }
});
test('route: rename changes name only, in file and index; rejects empty', async () => {
  const g = memGithub(seed());
  try {
    const r = await post(g, { action: 'rename', id: 'cellshock', name: '  Cell Shock Bio ' });
    assert.strictEqual(r.profile.id, 'cellshock');
    assert.strictEqual(JSON.parse(g.files['profiles/cellshock.json']).name, 'Cell Shock Bio');
    assert.deepStrictEqual(JSON.parse(g.files['profiles/index.json']).profiles, [{ id: 'cellshock', name: 'Cell Shock Bio' }]);
    await assert.rejects(post(g, { action: 'rename', id: 'cellshock', name: '   ' }), e => e.code === 400);
    await assert.rejects(post(g, { action: 'rename', id: 'nope', name: 'x' }), e => e.code === 400);
  } finally { g.restore(); }
});
test('route: rename restores the profile file when the index write fails', async () => {
  const g = memGithub(seed(), { failPut: p => p === 'profiles/index.json' });
  try {
    const before = g.files['profiles/cellshock.json'];
    await assert.rejects(post(g, { action: 'rename', id: 'cellshock', name: 'Other' }), /boom/);
    assert.deepStrictEqual(JSON.parse(g.files['profiles/cellshock.json']), JSON.parse(before));
  } finally { g.restore(); }
});
test('clean handles clip_threshold', () => {
  const c = v => P.clean({ id: 'x', name: 'x', clip_threshold: v }).clip_threshold;
  assert.strictEqual(c(0.31), 0.31);
  assert.strictEqual(c('0.31'), 0.31);
  for (const bad of ['', '  ', null, 0, 1, 1.5, -0.2, 'abc', true]) assert.strictEqual(c(bad), null, String(bad));
  assert.strictEqual(P.clean({ id: 'x', name: 'x' }).clip_threshold, null);
});
