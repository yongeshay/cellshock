Ten hard cases plus one empty frame for `tests/test_reframe.py`: profile, back to camera, seated, occluded, animal,
product, low angle, subject entering late, two-shot, motion blur.
Sources: Intel sample videos (https://github.com/intel-iot-devkit/sample-videos, CC BY 4.0); `04-occluded` and
`07-low-angle` are short excerpts from the torchvision test assets (HMDB51 / Kinetics clips); `05-animal` is the
darknet sample photo `dog.jpg` with a slow zoom.
`11-standing-full-body` is a 320x1080 strip cut from the 1080p Intel worker-zone clip and enlarged to 1080x3644 (a whole standing person in a 1080-wide frame narrower than 9:16), to exercise the pan at full output size.
`12-landscape-1080p` is 1.2 s of the same clip at full 1920x1080.
`13-vertical-1080x1920` is a 2.0 s cut of real vertical 1080x1920 footage (a woman in a lab coat), already 9:16, so the largest window is the whole frame.
