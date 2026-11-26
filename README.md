# AI Music Generation

This project trains a two-layer recurrent neural network on 12 original MIDI melodies, then samples a new sequence of pitches and exports it as MIDI and WAV. The supplied corpus is small and monophonic. The model learns pitch sequences, and the exporter gives each generated note a fixed eighth-note step.

## Run

Requires Python 3.10+ and NumPy.

```powershell
python -m pip install -r requirements.txt
python music.py train
python music.py generate
```

Open `output/melody.wav` in an audio player or import `output/melody.mid` into a music editor. A trained checkpoint and one generated sample are included. To produce another sample, run `python music.py generate --seed 23 --output output/second-melody`.

## Corpus and model

- `dataset/` contains the MIDI corpus. Run `python create_corpus.py` to recreate it from its original note patterns.
- Use `python music.py train --dataset path/to/midi` to train on another folder of format 0 or 1 MIDI files. The parser reads the busiest melodic track and keeps the highest pitch at each onset.
- Training builds fixed-length next-note windows from the original and transposed sequences. The recurrent layers are optimized with backpropagation through time and Adam. The reported loss measures fit on the training data.
- `generate --help` lists the controls for note count, tempo, sampling temperature, starting pitch and random seed.

See the [run report](REPORT.md) for screenshots and results.
