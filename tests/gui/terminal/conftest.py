"""The terminal front end needs POSIX terminals and shared memory."""

import sys

if sys.platform == "win32":
    collect_ignore_glob = ["test_*.py"]
