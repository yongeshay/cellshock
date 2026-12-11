// GET -> providers.json (written by `python -m engine.providers`). Falls back to the built-in list.
const L = require('./_lib');
const FALLBACK = {
  brain: [{ name: 'claude', label: 'Claude (API)', description: 'Text and vision: Haiku for checks, Sonnet for writing', options: {
    research_model: { type: 'select', label: 'Research model', choices: ['claude-sonnet-5-5', 'claude-haiku-5-5'], default: 'claude-sonnet-5-5' },
    writer_model: { type: 'select', label: 'Script model', choices: ['claude-sonnet-5-5', 'claude-haiku-5-5'], default: 'claude-sonnet-5-5' },
    factcheck_model: { type: 'select', label: 'Fact-check model', choices: ['claude-sonnet-5-5', 'claude-haiku-5-5'], default: 'claude-sonnet-5-5' },
    classify_model: { type: 'select', label: 'Checks model (watermark, subject, yes/no)', choices: ['claude-sonnet-5-5', 'claude-haiku-5-5'], default: 'claude-haiku-5-5' },
    web_search: { type: 'bool', label: 'Web search', default: true } } }],
  voice: [{ name: 'kokoro', label: 'Kokoro (open source)', description: 'Fast, free, runs on GitHub', options: {
    voice: { type: 'select', label: 'Voice', choices: ['af_heart', 'af_bella', 'af_nicole', 'am_michael', 'am_fenrir', 'bf_emma', 'bm_george'], default: 'af_heart' },
    speed: { type: 'number', label: 'Speed', min: 0.8, max: 1.3, step: 0.05, default: 1.05 } } }],
  images: [{ name: 'kaggle_sdxl', label: 'SDXL on Kaggle (free GPU)', description: 'AI art per scene', options: {
      style: { type: 'text', label: 'Style', default: '' }, options: { type: 'number', label: 'Options per scene', min: 1, max: 4, step: 1, default: 2 } } },
    { name: 'none', label: 'None (code-drawn)', description: 'Fastest; gradient + animated overlays', options: {} }],
  clips: [{ name: 'none', label: 'None', description: 'Still images with camera moves', options: {} },
    { name: 'kaggle_wan', label: 'Wan 2.2 on Kaggle', description: 'Short AI video clips (slow)', options: {} }],
  music: [{ name: 'synth', label: 'Original synth bed', description: 'Made from scratch, no rights issues', options: {
    bpm: { type: 'number', label: 'Tempo (bpm)', min: 70, max: 140, step: 1, default: 96 },
    level: { type: 'number', label: 'Music level', min: 0, max: 0.6, step: 0.02, default: 0.22 } } }],
};
module.exports = L.route(['GET'], async () => {
  const f = await L.getFile('providers.json');
  if (!f) return { ...FALLBACK, _fallback: true };
  try { return JSON.parse(f.text); } catch { return { ...FALLBACK, _fallback: true }; }
});
module.exports.FALLBACK = FALLBACK;
