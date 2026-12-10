import argparse
from pathlib import Path

import poopeyasr
from pynput import keyboard

from dictate import Dictation


def load_boost_words(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="Hold a key, speak Thai or English, release to paste.")
    parser.add_argument("--key", default="alt_r", help="pynput Key name to hold (default: alt_r = right Option)")
    parser.add_argument("--boost", type=Path, default=Path(__file__).with_name("boost.txt"))
    args = parser.parse_args()

    print("Loading Paxa PoopeyASR…", flush=True)
    model = poopeyasr.load(weights="int8")
    boost = load_boost_words(args.boost)
    dictation = Dictation(model, boost, getattr(keyboard.Key, args.key))
    print(f"Ready. Hold {args.key} to talk. Boost words: {len(boost)}. Ctrl-C to quit.", flush=True)

    with keyboard.Listener(on_press=dictation.on_press, on_release=dictation.on_release) as listener:
        listener.join()


if __name__ == "__main__":
    main()
