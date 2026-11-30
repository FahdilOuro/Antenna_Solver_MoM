"""
Console messages that never fail on a narrow-encoding output stream.

Some messages of the solver use symbols such as λ, Ω, θ, ≈, ≥, → or ✓. On Windows,
when standard output is redirected to a file or a pipe, Python encodes it with
the ANSI code page (cp1252), which has none of them, and print() raises
UnicodeEncodeError: the simulation stops on a message.

console_print() writes the text unchanged whenever the stream can encode it
(terminals, Jupyter, any UTF-8 stream); otherwise it writes the same text with
ASCII stand-ins for those symbols (λ -> lambda, Ω -> Ohm, ✓ -> OK, ...), and "?"
for any other character the stream cannot encode.
"""
import sys

_ASCII_STAND_INS = str.maketrans({
    "λ": "lambda",
    "Ω": "Ohm",
    "θ": "theta",
    "φ": "phi",
    "η": "eta",
    "≈": "~",
    "≥": ">=",
    "≤": "<=",
    "→": "->",
    "✓": "OK",
    "✗": "X",
    "🔹": "*",
    "⚠": "!",
    "️": "",          # emoji variation selector (in "⚠️")
})


def to_ascii_stand_ins(text):
    """Text with the solver's symbols replaced by ASCII stand-ins."""
    return text.translate(_ASCII_STAND_INS)


def console_print(*args, sep=" ", end="\n", file=None, flush=False):
    """Same signature and output as print(), but never raises UnicodeEncodeError."""
    stream = sys.stdout if file is None else file
    if stream is None:                      # pythonw: no console at all
        return
    sep = " " if sep is None else sep       # print() treats None as the default
    end = "\n" if end is None else end
    text = sep.join(map(str, args)) + end
    try:
        stream.write(text)
    except UnicodeEncodeError:
        encoding = getattr(stream, "encoding", None) or "ascii"
        stream.write(to_ascii_stand_ins(text).encode(encoding, errors="replace").decode(encoding))
    if flush:
        stream.flush()
