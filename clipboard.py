import os
import subprocess
import time

from pynput import keyboard

UTF8_ENV = {**os.environ, "LANG": "en_US.UTF-8"}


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
