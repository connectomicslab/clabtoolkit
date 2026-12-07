#!/usr/bin/env bash
# Verify clabtoolkit the way a *user* gets it, not the way a developer sees it.
#
# Reviewer 1 reported failures "on a stock installation". Those cannot be
# reproduced from a developer checkout, because three things hide them:
#
#   1. every local env here is an EDITABLE install (pip install -e), which
#      always resolves to the working tree, never to installed files;
#   2. running from the repo root makes `import clabtoolkit` pick up ./clabtoolkit
#      regardless of what is installed;
#   3. package-data problems only ever appear in a BUILT artifact.
#
# This script removes all three. Usage:
#
#   scripts/verify_stock_install.sh                # build HEAD, test it
#   scripts/verify_stock_install.sh v0.4.4         # build a tag, test it
#   scripts/verify_stock_install.sh --pypi 0.4.5   # test what users downloaded
#   scripts/verify_stock_install.sh --cold         # full cold install (needs network)
#
# By default dependencies are reused from the surrounding environment so the run
# is fast; clabtoolkit itself is always installed non-editable into a private
# venv, and the script ABORTS if the import does not resolve there. Use --cold
# for a true from-scratch install, which is what CI should run before a release.
#
set -euo pipefail

# Use the interpreter that owns the dependencies. Override with PYTHON=...
PYTHON="${PYTHON:-python3}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="$(mktemp -d)"
trap 'echo; echo "workdir kept at: $WORK"' EXIT

MODE="local"; REF="HEAD"; COLD=0
ARGS=("$@")
for i in "${!ARGS[@]}"; do
    case "${ARGS[$i]}" in
        --cold) COLD=1 ;;
        --pypi) MODE="pypi"; REF="${ARGS[$((i+1))]:-}" ;;
        -*) ;;
        *) [[ "${ARGS[$((i-1))]:-}" == "--pypi" ]] || REF="${ARGS[$i]}" ;;
    esac
done

echo "=============================================================="
echo " stock-installation check   mode=$MODE  ref=${REF:-latest}"
echo "=============================================================="

# ---- 1. obtain a real built artifact ------------------------------------
mkdir -p "$WORK/pkg"
if [[ "$MODE" == "local" ]]; then
    echo ">> exporting $REF to a clean tree (no working-tree contamination)"
    git -C "$REPO" archive "$REF" | tar -x -C "$WORK/pkg"
    echo ">> building the wheel"
    ( cd "$WORK/pkg" && "$PYTHON" -m build --wheel --no-isolation >/dev/null 2>&1 )
    WHEEL="$(ls "$WORK"/pkg/dist/*.whl)"
else
    echo ">> downloading clabtoolkit==$REF from PyPI (what users actually get)"
    pip download --no-deps --dest "$WORK/pkg/dist" "clabtoolkit==$REF" >/dev/null
    WHEEL="$(ls "$WORK"/pkg/dist/*.whl 2>/dev/null || ls "$WORK"/pkg/dist/*.tar.gz)"
fi
echo "   artifact: $(basename "$WHEEL")"

# ---- 2. does the artifact even contain the bundled configuration? -------
echo
echo ">> [A] package-data check: are config/*.json inside the artifact?"
"$PYTHON" - "$WHEEL" <<'PY'
import sys, zipfile, tarfile, json, io
p = sys.argv[1]
if p.endswith(".whl"):
    z = zipfile.ZipFile(p); names = z.namelist(); read = z.read
else:
    t = tarfile.open(p); names = t.getnames()
    read = lambda n: t.extractfile(n).read()
cfg = [n for n in names if "/config/" in n and n.endswith(".json")]
print("   config members:", [n.split("/config/")[-1] for n in cfg] or "NONE")
viz = [n for n in cfg if n.endswith("viz_views.json")]
if not viz:
    print("   FAIL: viz_views.json is not in the artifact"); sys.exit(1)
keys = list(json.loads(read(viz[0])).keys())
print("   viz_views.json keys:", keys)
need = {"figure_conf", "views_conf", "layouts_conf", "themes_conf"}
missing = need - set(keys)
print("   FAIL: missing", missing) if missing else print("   OK: all required keys present")
sys.exit(1 if missing else 0)
PY

# ---- 3. install it NON-editable into an isolated interpreter ------------
echo
if [[ "$COLD" == "1" ]]; then
    echo ">> [B] cold install: isolated venv, all dependencies resolved from scratch"
    "$PYTHON" -m venv "$WORK/venv"
    "$WORK/venv/bin/pip" install --quiet --upgrade pip
    "$WORK/venv/bin/pip" install "$WHEEL"
else
    echo ">> [B] fast mode: private venv reusing ambient deps, clabtoolkit non-editable"
    "$PYTHON" -m venv --system-site-packages "$WORK/venv"
    "$WORK/venv/bin/pip" install --quiet --no-deps --upgrade "$WHEEL"
    # Must match step [C]: PYTHONNOUSERSITE=1 hides ~/.local, so deps installed
    # into the user site are NOT reusable and the check has to see that too.
    if ! PYTHONNOUSERSITE=1 "$WORK/venv/bin/python" -c "import numpy, nibabel, pyvista" 2>/dev/null; then
        echo
        echo "   ERROR: '$PYTHON' does not provide clabtoolkit's runtime dependencies,"
        echo "          so fast mode has nothing to reuse. Either:"
        echo "            - activate the env that has them, or set PYTHON=/path/to/python, or"
        echo "            - re-run with --cold to install everything from scratch (needs network)."
        exit 2
    fi
fi

# ---- 4. run the reviewer's repro from a NEUTRAL directory ---------------
echo
echo ">> [C] running the reviewer's reproduction from OUTSIDE the repo"
mkdir -p "$WORK/neutral"
cd "$WORK/neutral"                      # critical: never run this from $REPO
PYVISTA_OFF_SCREEN=true PYTHONNOUSERSITE=1 "$WORK/venv/bin/python" - <<'PY'
import sys, os, numpy as np

import clabtoolkit
loc = os.path.abspath(clabtoolkit.__file__)
print("   imported from :", loc)
assert "site-packages" in loc, f"NOT testing the installed copy! resolved to {loc}"
print("   version       :", getattr(clabtoolkit, "__version__", "n/a"))

fails = []

# C1 - the bundled config must be found relative to the *installed* package
from clabtoolkit.visualizationtools import BrainPlotter
p = BrainPlotter()
for k in ["figure_conf", "views_conf", "layouts_conf", "themes_conf"]:
    ok = hasattr(p, k)
    print(f"   BrainPlotter.{k:12s}: {'present' if ok else 'MISSING'}")
    if not ok: fails.append(f"BrainPlotter lacks {k}")

# C2 - the exact repro from the review: a minimal three-vertex surface
from clabtoolkit.surfacetools import Surface
s = Surface(vertices=np.array([[0.,0,0],[1.,0,0],[0,1.,0]]), faces=np.array([[0,1,2]]))
for name, fn in [("Surface.plot", lambda: s.plot()),
                 ("plot_hemispheres", lambda: BrainPlotter().plot_hemispheres(s, s)),
                 ("plot_scene", lambda: BrainPlotter().plot_scene(s))]:
    try:
        fn(); print(f"   {name:18s}: OK")
    except Exception as e:
        print(f"   {name:18s}: {type(e).__name__}: {e}")
        fails.append(f"{name}: {type(e).__name__}")

# C3 - README quickstart, verbatim
try:
    import clabtoolkit.bidstools as bids
    bids.load_bids_json()
    ent = bids.str2entity("sub-01_ses-M00_T1w.nii.gz")
    print("   README quickstart :", ent)
except Exception as e:
    print("   README quickstart : FAILED", type(e).__name__, e); fails.append("quickstart")

print()
print("   RESULT:", "PASS" if not fails else "FAIL -> " + "; ".join(fails))
sys.exit(1 if fails else 0)
PY
echo
echo "stock-installation check completed"
