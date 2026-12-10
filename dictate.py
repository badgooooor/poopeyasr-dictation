import argparse
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

import poopeyasr
import sounddevice as sd
from pynput import keyboard

UTF8_ENV = {**os.environ, "LANG": "en_US.UTF-8"}
END_OF_SPEECH = None


def read_clipboard() -> str:
    return subprocess.run(["pbpaste"], capture_output=True, text=True, env=UTF8_ENV).stdout


def write_clipboard(text: str) -> None:
    # pbcopy decodes stdin using the locale; without UTF-8 Thai text arrives garbled.
    subprocess.run(["pbcopy"], input=text, text=True, env=UTF8_ENV)


def paste(text: str, typist: keyboard.Controller) -> None:
    previous = read_clipboard()
    write_clipboard(text)
    with typist.pressed(keyboard.Key.cmd):
        typist.tap("v")
    time.sleep(0.3)
    write_clipboard(previous)


def load_boost_words(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class Dictation:
    def __init__(self, model, boost: list[str], hotkey: keyboard.Key):
        self.model = model
        self.boost = boost
        self.hotkey = hotkey
        self.typist = keyboard.Controller()
        self.pieces: queue.Queue = queue.Queue()
        self.mic: sd.InputStream | None = None
        self.worker: threading.Thread | None = None

    def on_press(self, key) -> None:
        if key != self.hotkey or self.mic is not None:
            return
        self.pieces = queue.Queue()
        self.worker = threading.Thread(target=self.transcribe, args=(self.pieces,), daemon=True)
        self.worker.start()
        self.mic = sd.InputStream(
            samplerate=poopeyasr.SR,
            channels=1,
            dtype="float32",
            blocksize=1600,
            callback=lambda data, frames, t, status: self.pieces.put(data[:, 0].copy()),
        )
        self.mic.start()
        print("🎙  listening…", flush=True)

    def on_release(self, key) -> None:
        if key != self.hotkey or self.mic is None:
            return
        self.mic.stop()
        self.mic.close()
        self.mic = None
        self.pieces.put(END_OF_SPEECH)

    def transcribe(self, pieces: queue.Queue) -> None:
        stream = self.model.stream(boost=self.boost) if self.boost else self.model.stream()
        while (piece := pieces.get()) is not END_OF_SPEECH:
            stream.feed(piece)
        text = stream.finish()["text"].strip()
        print(f"→ {text}" if text else "(nothing heard)", flush=True)
        if text:
            paste(text, self.typist)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hold a key, speak Thai or English, release to paste.")
    parser.add_argument("--key", default="alt_r", help="pynput Key name to hold (default: alt_r = right Option)")
    parser.add_argument("--boost", type=Path, default=Path(__file__).with_name("boost.txt"))
    parser.add_argument("--weights", default="int8", choices=["int8", "fp32"])
    args = parser.parse_args()

    print("Loading Paxa PoopeyASR…", flush=True)
    model = poopeyasr.load(weights=args.weights)
    boost = load_boost_words(args.boost)
    dictation = Dictation(model, boost, getattr(keyboard.Key, args.key))
    print(f"Ready. Hold {args.key} to talk. Boost words: {len(boost)}. Ctrl-C to quit.", flush=True)

    with keyboard.Listener(on_press=dictation.on_press, on_release=dictation.on_release) as listener:
        listener.join()


if __name__ == "__main__":
    main()
