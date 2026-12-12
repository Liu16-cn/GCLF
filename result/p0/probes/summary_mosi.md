# Probe summary (mosi, seeds 1111,1112,1113)

audio_delta = MAE change of the audio head when audio and video are
replaced by their test-set per-dimension mean. A head that needs its
modality shows a large positive delta; ~0 means it reads language.

| variant | seeds | audio head MAE (clean) | audio_delta | video_delta | fused_delta | const MAE |
|---|---|---|---|---|---|---|
| dlf | 3 | 0.7636 | +0.0003 | +0.0003 | -0.0007 | 1.4644 |
| dlf-plus | 3 | 0.7537 | +0.0005 | +0.0006 | +0.0005 | 1.4644 |
| gclf-legacy | 3 | 0.7397 | +0.0001 | +0.0004 | +0.0004 | 1.4644 |
| gclf-new | 3 | 0.7460 | +0.0003 | +0.0006 | +0.0007 | 1.4644 |
