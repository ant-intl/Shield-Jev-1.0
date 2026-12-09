"""Mirror process output into the experiment directory."""
import atexit
import sys


class Tee:
    def __init__(self, terminal, log):
        self.terminal, self.log = terminal, log
    def write(self, text):
        self.terminal.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)
    def flush(self):
        self.terminal.flush()
        self.log.flush()
    def isatty(self):
        return False


def capture_console(directory, filename="console.log"):
    log = (directory / filename).open('a', buffering=1, encoding='utf-8')
    original_out, original_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = Tee(original_out, log), Tee(original_err, log)
    def close():
        sys.stdout, sys.stderr = original_out, original_err
        log.close()
    atexit.register(close)
