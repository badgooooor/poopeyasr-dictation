import queue
import threading

import poopeyasr
import sounddevice as sd
from pynput import keyboard

from clipboard import paste

END_OF_SPEECH = None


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
        print("listening…", flush=True)

    def on_release(self, key) -> None:
        if key != self.hotkey or self.mic is None:
            return
        self.mic.stop()
        self.mic.close()
        self.mic = None
        self.pieces.put(END_OF_SPEECH)

    def transcribe(self, pieces: queue.Queue) -> None:
        stream = self.model.stream(boost=self.boost or None)
        while (piece := pieces.get()) is not END_OF_SPEECH:
            stream.feed(piece)
        text = stream.finish()["text"].strip()
        print(f"→ {text}" if text else "(nothing heard)", flush=True)
        if text:
            paste(text, self.typist)
