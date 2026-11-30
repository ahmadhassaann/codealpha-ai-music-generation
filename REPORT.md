# AI Music Generation — Run Report

The two-layer recurrent neural network trained for 60 epochs on 12 original MIDI files. Training used 480 next-note windows and a vocabulary of 22 pitches. Training loss went from 3.021 after the first epoch to 0.742 at the end. The loss describes fit on the training corpus.

The trained model generated a 32-note melody at 104 BPM. The exported mono WAV was verified to contain audio and runs for 9.23 seconds at 22,050 Hz.

- [Waveform and audio player screenshot](results/03-music-generation.png)
- [WAV](results/03-melody.wav) and [MIDI](results/03-melody.mid)
- [Model checkpoint](results/03-melody-model.npz) and [training log](results/03-training.log)

See the [training and generation commands](README.md).
