# poopeyasr-cc-dictation

Hold-to-talk Thai/English dictation for macOS (Claude Code or any app), using
[Paxa PoopeyASR by Paxa Labs](https://huggingface.co/paxalabs/paxa-poopeyasr-50m).

## Pre-requisite

- HuggingFace account
- Python and `uv`

## Setup

1. Accept the model terms at https://huggingface.co/paxalabs/paxa-poopeyasr-50m
2. In terminal, log in HuggingFace with `hf auth login`
3. Run `uv sync` to install dependencies
4. Grant your terminal app: Microphone, Accessibility, Input Monitoring
   (System Settings → Privacy & Security)

## Run

```bash
uv run dictate.py              # hold Right ⌥, speak, release → text pasted
uv run dictate.py --key ctrl_r # different hotkey
```

Add names/terms to `boost.txt`, one per line.
