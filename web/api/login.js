// POST {password} -> sets the session cookie. GET -> {authed}. DELETE -> logs out.
const L = require('./_lib');
module.exports = L.route(['GET', 'POST', 'DELETE'], async (req, res) => {
  if (req.method === 'GET') return { authed: L.authed(req) };
  if (req.method === 'DELETE') { res.setHeader('Set-Cookie', 'studio=; Path=/; Max-Age=0; HttpOnly; Secure; SameSite=Lax'); return { ok: true }; }
  const { password } = await L.body(req);
  await new Promise(r => setTimeout(r, 300)); // slow down guessing
  if (!L.checkPassword(password)) throw new L.HttpError(401, 'Wrong password');
  res.setHeader('Set-Cookie', L.makeCookie());
  return { ok: true };
}, { open: true });
