# Watermark fixtures

Real frames of the two watermarked clips that reached the video in live run `run-010` (10 Dec 2026):

- `pathe-0..2.jpg`: beat 8, Internet Archive item `youtube-HyAQzR4H3FA`. British Pathé logo, top right.
- `tiktok-0..2.jpg`: beat 9, Internet Archive item `TikTok-6986712304184265990`. TikTok mark and username, bottom right.

They are cut from the rendered video `run-010-v1.mp4` (the source site cannot be reached from the test machine), cropped so
that none of the channel's own caption or corner text is in the picture. So the mark's place in the frame is close to, but
not exactly, its place in the source clip.

`python -m engine.pipeline watermarks` shows these and some clean clips to the real vision model and writes
`runs/_watermark.json`.
