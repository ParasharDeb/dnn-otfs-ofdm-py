"""MATLAB ``diary`` equivalent: mirror stdout to a log file."""
import sys


class Tee:
    def __init__(self, path: str):
        self._file = open(path, "w", encoding="utf-8")
        self._stdout = sys.stdout

    def write(self, s):
        self._stdout.write(s)
        self._file.write(s)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def __enter__(self):
        sys.stdout = self
        return self

    def __exit__(self, *exc):
        sys.stdout = self._stdout
        self._file.close()
        return False
