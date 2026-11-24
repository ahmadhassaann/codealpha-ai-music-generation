"""Train a melody model from MIDI and generate playable MIDI and WAV files."""

import argparse
import wave
from pathlib import Path

import numpy as np

from midi import read_melody, write_melody
from rnn import MelodyRNN, softmax, train

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "output" / "melody-model.npz"


def train_model(args):
    paths = sorted(path for path in args.dataset.rglob("*") if path.suffix.lower() in {".mid", ".midi"})
    melodies = [read_melody(path) for path in paths]
    melodies = [melody for melody in melodies if len(melody) > args.context]
    if not melodies:
        raise ValueError(f"No MIDI melodies with at least {args.context + 1} notes in {args.dataset}")

    augmented = [
        [pitch + shift for pitch in melody]
        for melody in melodies
        for shift in (-2, -1, 0, 1, 2)
        if min(melody) + shift >= 0 and max(melody) + shift <= 127
    ]
    pitches = sorted({pitch for melody in augmented for pitch in melody})
    to_token = {pitch: index for index, pitch in enumerate(pitches)}
    windows = np.array([
        [to_token[pitch] for pitch in melody[start:start + args.context + 1]]
        for melody in augmented
        for start in range(len(melody) - args.context)
    ])
    rng = np.random.default_rng(args.seed)
    model = MelodyRNN(len(pitches), args.hidden, rng)
    print(f"Training on {len(melodies)} MIDI files | {len(windows)} windows | {len(pitches)} pitches")
    train(model, windows[:, :-1], windows[:, 1:], args.epochs, rng)
    args.model.parent.mkdir(parents=True, exist_ok=True)
    with args.model.open("wb") as file:
        np.savez_compressed(file, pitches=pitches, start_notes=[melody[0] for melody in melodies], **model.params)
    print(f"Saved model to {args.model}")


def write_wav(path, notes, bpm):
    rate = 22050
    step = round(rate * 30 / bpm)
    duration = round(step * 200 / 240)
    time = np.arange(duration) / rate
    attack = np.minimum(1, time / 0.008)
    release = np.minimum(1, (time[-1] - time) / 0.045)
    envelope = attack * release * np.exp(-3 * time)
    audio = np.zeros(len(notes) * step)
    for index, pitch in enumerate(notes):
        radians = 2 * np.pi * 440 * 2 ** ((pitch - 69) / 12) * time
        tone = np.sin(radians) + 0.3 * np.sin(2 * radians) + 0.12 * np.sin(3 * radians)
        audio[index * step:index * step + duration] = 0.55 * envelope * tone
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes((audio * 32767).astype("<i2").tobytes())


def generate(args):
    rng = np.random.default_rng(args.seed)
    with np.load(args.model, allow_pickle=False) as checkpoint:
        pitches = checkpoint["pitches"].tolist()
        hidden_size = len(checkpoint["bias1"])
        # Initialize without advancing the random stream used for sampling.
        model = MelodyRNN(len(pitches), hidden_size, np.random.default_rng(0))
        model.params = {name: checkpoint[name] for name in model.params}
        start = args.start_note if args.start_note is not None else int(rng.choice(checkpoint["start_notes"]))
    if start not in pitches:
        raise ValueError("The model was not trained on the selected starting pitch")

    state = model.initial_state(1)
    token = pitches.index(start)
    notes = [start]
    for _ in range(args.notes - 1):
        logits, state = model.step(np.array([token]), state)
        token = rng.choice(len(pitches), p=softmax(logits[0] / args.temperature))
        notes.append(pitches[token])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    midi_path = args.output.with_suffix(".mid")
    wav_path = args.output.with_suffix(".wav")
    write_melody(midi_path, notes, args.bpm)
    write_wav(wav_path, notes, args.bpm)
    print(f"Generated {len(notes)} notes at {args.bpm} BPM")
    print(f"MIDI: {midi_path}")
    print(f"WAV:  {wav_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    learning = commands.add_parser("train", help="Train a model on local MIDI files")
    learning.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    learning.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    learning.add_argument("--epochs", type=int, default=60)
    learning.add_argument("--context", type=int, default=8)
    learning.add_argument("--hidden", type=int, default=40)
    learning.add_argument("--seed", type=int, default=42)

    sampling = commands.add_parser("generate", help="Generate a melody from a trained model")
    sampling.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    sampling.add_argument("--output", type=Path, default=ROOT / "output" / "melody")
    sampling.add_argument("--notes", type=int, default=32)
    sampling.add_argument("--bpm", type=int, default=104)
    sampling.add_argument("--temperature", type=float, default=0.85)
    sampling.add_argument("--seed", type=int, default=17)
    sampling.add_argument("--start-note", type=int)
    args = parser.parse_args()

    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    try:
        if args.mode == "train":
            if min(args.epochs, args.context, args.hidden) < 1:
                parser.error("--epochs, --context and --hidden must be positive")
            train_model(args)
        else:
            if not (1 <= args.notes <= 1024 and 30 <= args.bpm <= 300 and 0.05 <= args.temperature <= 5):
                parser.error("Use 1–1024 notes, 30–300 BPM and a temperature from 0.05 to 5")
            generate(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
