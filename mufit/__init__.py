from .main import *  # noqa: F401,F403 - keep `from mufit import *` working for existing scripts
from .main import (METHODS, METRICS, FitCancelled, MultiFitter, Profile, ProfileGenerator,  # noqa: F401
                   SimThis, main, metrics, score)
from .model import EXAMPLE_MODEL, ModelError, compile_model, parse_model  # noqa: F401

__version__ = "0.2.0"
