"""Entry point for the standalone executable (PyInstaller): start the UI and open the browser."""
import multiprocessing
import sys

from mufit.ui import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
