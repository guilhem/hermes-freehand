#!/bin/sh
set -eu

hermes_dir=${HERMES_AGENT_DIR:-$HOME/.hermes/hermes-agent}
hermes_dir=$(CDPATH='' cd -- "$hermes_dir" && pwd -P)
CDPATH='' cd -- "$(dirname -- "$0")/.."
project_dir=$(pwd -P)
python=$project_dir/.venv/bin/python
if [ ! -x "$project_dir/.venv/bin/pytest" ]; then
    printf '%s\n' 'Install pytest into the project .venv before running this script.' >&2
    exit 1
fi

# Read Hermes PM's committed generation without running the launcher (which
# can sync or repair the install) or changing either environment.
hermes_site=$("$python" -IB -c '
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
os.environ["HERMES_HOME"] = str(root.parent)
os.environ.pop("HERMES_INSTALL_STATE_DIR", None)
from pm.environments import committed_venv, site_packages, venv_python_version

# A read-only source checkout need not be a PM installation. Use a test-only
# dependency venv when provided; otherwise borrow the installed generation.
if override := os.environ.get("HERMES_TEST_DEPS_VENV"):
    venv = Path(override).resolve(strict=True)
else:
    venv = committed_venv(root)
    if venv is None:
        installed = Path.home() / ".hermes" / "hermes-agent"
        os.environ["HERMES_HOME"] = str(installed.parent)
        venv = committed_venv(installed)
if venv is None:
    sys.exit(f"No dependency environment for {root}; set HERMES_TEST_DEPS_VENV")
built = venv_python_version(venv)
if built is not None and built != sys.version_info[:2]:
    sys.exit(f"Rebuild the project .venv with Python {built[0]}.{built[1]}")
site = site_packages(venv)
if not site.is_dir():
    sys.exit(f"Missing Hermes site-packages: {site}")
print(site)
' "$hermes_dir")

# Keep test state and caches inside the project venv, not the live Hermes home.
HERMES_HOME=$project_dir/.venv/hermes-home
TMPDIR=$project_dir/.venv/tmp
mkdir -p "$HERMES_HOME" "$TMPDIR"
unset PYTHONHOME
export HERMES_HOME TMPDIR
HOME=$project_dir/.venv/test-home
mkdir -p "$HOME"
export HOME
# Host imports in a test must not relaunch pytest or install into test homes.
export HERMES_DISABLE_LAZY_INSTALLS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$hermes_dir:$hermes_site"
export PYTEST_ADDOPTS="${PYTEST_ADDOPTS:+$PYTEST_ADDOPTS }-o cache_dir=.venv/pytest-cache"
exec "$project_dir/.venv/bin/pytest" "$@"
