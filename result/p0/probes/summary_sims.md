# Probe summary (sims, seeds 1111,1112)

audio_delta = MAE change of the audio head when audio and video are
replaced by their test-set per-dimension mean. A head that needs its
modality shows a large positive delta; ~0 means it reads language.

| variant | seeds | audio head MAE (clean) | audio_delta | video_delta | fused_delta | const MAE |
|---|---|---|---|---|---|---|
| dlf | 2 | 0.5380 | -0.0029 | +0.0009 | +0.0001 | 0.5892 |
| gclf-new | 2 | 0.5375 | -0.0058 | +0.0002 | -0.0011 | 0.5892 |
