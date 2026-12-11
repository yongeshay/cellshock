# Confirmation fixtures

Frames cut from the rendered live video run-011-v1 (1080x1920), 3 per case, scaled to 512 px wide, cropped to the part of the screen that shows the clip:
`ffmpeg -v error -y -ss T -i run-011-v1.mp4 -frames:v 1 -vf "crop=...,scale=512:-2" out.jpg`

| case | times (s) | crop | target | expected verdict |
|---|---|---|---|---|
| rocket-clouds-{0,1,2} | 12.6, 13.5, 14.4 | 980:880:50:300 | rocket lifting off from a launch pad | reject (the clip shows clouds, no rocket) |
| turbines-field-{0,1,2} | 17.2, 18.5, 19.8 | 1000:520:40:640 | wind turbines rotating in a field | reject (the clip shows an empty field) |
| jellyfish-{0,1,2} | 22.8, 23.6, 24.4 | 980:880:50:300 | jellyfish swimming in dark water | accept (control) |
| locomotive-{0,1,2} | 6.6, 7.8, 9.0 | 980:880:50:300 | steam locomotive pulling a train | accept (control) |
| waves-{0,1,2} | 3.6, 4.7, 5.9 | 980:880:50:300 | ocean waves breaking on a sandy beach | accept (control) |

The `confirm` stage (`python -m engine.pipeline confirm`) shows each frame to the real vision model and writes `runs/_confirm.json`; counts use the middle frame (1) of each case.
