import os
from pathlib import Path


def product_path(relative):
    return str(Path(os.environ["LUMOS_X5_ROOT"]) / relative)
