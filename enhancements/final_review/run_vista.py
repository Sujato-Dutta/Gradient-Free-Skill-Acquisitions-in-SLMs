"""Launch experiment code with Vista system packages taking precedence."""

import os
from pathlib import Path
import runpy
import sys


def main():
    # Resolve the system copy first. The optional shared tree can contain
    # partially copied packages from a different project environment.
    import torch

    extra = os.environ.get("WSP_VISTA_EXTRA_SITE")
    if extra:
        sys.path.append(extra)
    from transformers import __version__ as transformers_version

    print("runtime", torch.__version__, transformers_version, sys.version.split()[0], flush=True)
    script = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(script.parent))
    sys.argv = sys.argv[1:]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
