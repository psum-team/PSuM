"""PsumError: the exception a call the runtime refused raises, in the layer a user writes against."""

from . import capi as C


class PsumError(RuntimeError):
    """A call the runtime refused. ``code`` is the code it gave, never translated. ``notes`` is
    what the runtime said of it, one string a note, the oldest first -- which family found it is
    said in the notes' own words; ``message`` is the same as one text, "; " between the notes.
    What a PsumError carries has been taken off the engine: it holds exactly its own failure,
    and nothing of that failure is left on the engine."""

    def __init__(self, code, notes=()):
        self.code, self.notes = code, list(notes)
        self.message = "; ".join(self.notes)
        super().__init__(self.message or f"{C.psum_status_name(code)} ({code})")
