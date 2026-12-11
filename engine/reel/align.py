"""Exact word timings: an open-source speech recognizer (sherpa-onnx zipformer) listens to each voice line,
and its timed tokens are matched back to the script words. Every visual and sound effect is placed on these times."""
import difflib, re
import numpy as np, soundfile as sf
from engine import models

norm = lambda w: re.sub(r"[^a-z0-9']", "", w.lower())


def align(lines, folder):
    import sherpa_onnx
    M = models.path("sherpa-onnx-zipformer-en-2023-06-26") + "/"
    rec = sherpa_onnx.OfflineRecognizer.from_transducer(encoder=M + "encoder-epoch-99-avg-1.int8.onnx", decoder=M + "decoder-epoch-99-avg-1.int8.onnx",
        joiner=M + "joiner-epoch-99-avg-1.int8.onnx", tokens=M + "tokens.txt", num_threads=2, decoding_method="greedy_search")
    out, report = [], []
    for i, text in enumerate(lines):
        a, sr = sf.read(f"{folder}/vo_{i}.wav")
        if sr != 16000:
            x = np.linspace(0, len(a) - 1, int(len(a) * 16000 / sr)); a = np.interp(x, np.arange(len(a)), a); sr = 16000
        s = rec.create_stream(); s.accept_waveform(sr, a.astype(np.float32)); rec.decode_stream(s); r = s.result
        hw = []
        for tok, ts in zip(r.tokens, r.timestamps):
            if tok.startswith((" ", "▁")) or not hw: hw.append([norm(tok), ts])
            else: hw[-1][0] += norm(tok)
        words = text.split(); sw = [norm(w) for w in words]
        sm = difflib.SequenceMatcher(None, sw, [h[0] for h in hw], autojunk=False)
        starts = [None] * len(words)
        for b in sm.get_matching_blocks():
            for k in range(b.size): starts[b.a + k] = hw[b.b + k][1]
        dur = len(a) / sr; known = [k for k, t in enumerate(starts) if t is not None]
        for k in range(len(words)):          # interpolate any word the recognizer missed
            if starts[k] is None:
                p = max([j for j in known if j < k], default=None); n = min([j for j in known if j > k], default=None)
                t0 = starts[p] if p is not None else 0.0; t1 = starts[n] if n is not None else dur - 0.2
                k0 = p if p is not None else -1; k1 = n if n is not None else len(words)
                starts[k] = t0 + (t1 - t0) * (k - k0) / (k1 - k0)
        starts = [max(0.0, t - 0.04) for t in starts]   # a hair early so text never lags the voice
        out.append([{"word": w, "start": round(t, 3), "end": round(starts[k + 1] if k + 1 < len(words) else dur, 3)} for k, (w, t) in enumerate(zip(words, starts))])
        report.append(f"{len(known)}/{len(words)}")
    return out, report
