"""Write the 12 original melodies included in this project as MIDI."""

from pathlib import Path

from midi import write_melody


MELODIES = {
    "morning_steps": [0, 2, 4, 7, 4, 2, 0, 2, 4, 5, 7, 9, 7, 4, 2, 0],
    "garden_path": [0, 4, 7, 4, 2, 5, 9, 5, 4, 7, 11, 7, 5, 4, 2, 0],
    "small_dance": [7, 7, 5, 4, 2, 4, 5, 2, 4, 4, 2, 0, 2, 4, 2, 0],
    "rain_at_dusk": [9, 7, 5, 4, 2, 4, 5, 4, 2, 0, 2, 5, 4, 2, 4, 0],
    "river_turn": [0, 2, 5, 4, 2, 4, 7, 5, 4, 7, 9, 7, 5, 4, 2, 0],
    "little_fanfare": [0, 0, 7, 7, 9, 7, 4, 2, 0, 4, 7, 12, 11, 7, 2, 0],
    "evening_waltz": [4, 7, 9, 7, 5, 4, 2, 5, 7, 5, 4, 2, 0, 4, 2, 0],
    "window_light": [0, 4, 5, 7, 4, 5, 2, 4, 5, 9, 7, 5, 4, 7, 2, 0],
    "long_way_home": [12, 11, 9, 7, 9, 7, 5, 4, 7, 5, 4, 2, 5, 4, 2, 0],
    "spring_bells": [7, 12, 7, 4, 5, 9, 5, 2, 4, 7, 4, 0, 2, 5, 2, 0],
    "paper_kite": [0, 5, 4, 2, 4, 9, 7, 4, 7, 12, 11, 7, 9, 7, 4, 0],
    "last_lantern": [0, 2, 4, 2, 0, 4, 7, 4, 5, 7, 9, 5, 4, 2, 2, 0],
}


if __name__ == "__main__":
    destination = Path(__file__).resolve().parent / "dataset"
    destination.mkdir(exist_ok=True)
    for index, (title, intervals) in enumerate(MELODIES.items()):
        tonic = 60 + (0, 2, 5, 7)[index % 4]
        write_melody(destination / f"{title}.mid", [tonic + interval for interval in intervals], 104)
    print(f"Wrote {len(MELODIES)} original MIDI melodies to {destination}")
