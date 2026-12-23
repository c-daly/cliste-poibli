# Signal codecs

The component library `cliste-codecs` translates signals into vector representations and provides readback operations where the representation supports them. Signal types, tensor layouts, calibration, coordinate conventions and model weights are codec-specific. The core memory API accepts the resulting finite complex vectors without requiring a sensor registry.

New operational representations use 2,048 coordinates. Select compatible learned model checkpoints at that width. Explicit width parameters support numerical tests and historical data.

## Digital text

```python
from cliste.codecs.text import read_utf8, utf8_vectors

text = "Rain in the garden."
rows = utf8_vectors(text)
assert read_utf8(rows) == text
```

The UTF-8 codec preserves ordered characters, including spaces and punctuation, using a supplied positional codebook. It can split a long string into several rows. Readback recovers the supplied digital text when the vectors remain compatible. This is a deterministic encoding of text, rather than a measure of learned language understanding.

## Image and audio states

| Interface | Input and output |
| --- | --- |
| [`Encoder`](../src/cliste/codecs/patches.py) | Image patches and sensor indices using a compatible `Givens` configuration. Produces individual appearance vectors. |
| [`NativeModel`](../src/cliste/codecs/vision.py) | Native RGB images with a compatible learned model. Provides overview and regional visual representations and readback. |
| [`AudioCodec`](../src/cliste/codecs/audio.py) and [`RobustAudioCodec`](../src/cliste/codecs/audio_candidates.py) | Calibrated mono audio. Both use the same framing and mel-processing stream, with different supported configurations and saved codec identities. |
| [`AudioPair`](../src/cliste/codecs/audio_pair.py) | Paired audio encoding and reconstruction using a compatible configuration and fitted artifacts. The encoder consumes mono PCM16 rows of 8,000 samples at 16 kHz. |

The fixed image and sound encodings can provide multiple independent parts to one memory occurrence. A model-backed vision or audio reconstruction requires the matching learned parameters. For audio reconstruction, reconstructed phase and some signal details are estimates. Do not use a different encoder/decoder pair on vectors from an unrelated representation.

## Geometry and motion

- [`encode_scan` and `decode_scan`](../src/cliste/codecs/lidar.py) encode planar range measurements and reconstruct using the supplied `ScanGeometry`. Its geometry identifies beam count, angular spacing and valid range.
- [`TrackPairs`](../src/cliste/codecs/track_pairs.py) provides a representation for track commands and measured transitions. [`TrackMotion`](../src/cliste/life/track_motion.py) admits the actual motion, action and available measured consequence into common Memory and derives selection evidence from those encounters. A caller supplies the observations and is responsible for physical execution and verification.
- [`offered`](../src/cliste/boundary.py) matches returned experience members against a caller-supplied set of alternatives.

Use the matching codec on both sides of storage and recall. The codecs do not make a physical action safe or establish that an unfamiliar observation will be interpreted correctly.
