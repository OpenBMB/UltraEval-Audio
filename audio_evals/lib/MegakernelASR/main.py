"""Run one prepared transcriber using the ASR request/reply/close protocol."""

from contextlib import redirect_stdout
import json
import sys


def load_transcriber(backend):
    if backend == "whisper":
        from wmk.transcriber import Transcriber
    elif backend == "voxtral":
        from vox.transcriber import Transcriber
    else:
        raise ValueError(f"Unknown megakernel backend: {backend}")
    return Transcriber()


def main(backend):
    # Keep model diagnostics off the line-oriented protocol stream.
    replies = sys.stdout
    with redirect_stdout(sys.stderr):
        transcriber = load_transcriber(backend)
        for line in sys.stdin:
            try:
                request_id, payload = line.split("->", 1)
                text = transcriber.transcribe_file(json.loads(payload)["audio"])
                if not isinstance(text, str):
                    raise TypeError("transcribe_file must return a string")
            except Exception as exc:
                message = " ".join(str(exc).splitlines())
                print(
                    f"Error: {type(exc).__name__}: {message}", file=replies, flush=True
                )
                continue
            transcript = " ".join(text.splitlines())
            print(f"{request_id}->{transcript}", file=replies, flush=True)
            if sys.stdin.readline().strip() != f"{request_id}->close":
                raise RuntimeError("Missing worker acknowledgement")


if __name__ == "__main__":
    main(sys.argv[1])
