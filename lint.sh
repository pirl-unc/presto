#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${PYTHON:-}" ]]; then
  if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
    PYTHON="${VIRTUAL_ENV}/bin/python"
  elif [[ -x ".venv/bin/python" ]]; then
    PYTHON=".venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

PYTHON_EXE="$("${PYTHON}" -c 'import sys; print(sys.executable)')"
REPO_ROOT="$(pwd -P)"

# `ruff check .`, not a hand-written directory list.
#
# The list was the bug: `scripts/` was missing from it, so the largest
# directory in the repo was invisible to CI and hid 383 findings. Appending
# `scripts/` would have fixed that instance and left the mechanism -- the next
# top-level package added would be silently unlinted the same way.
#
# What must NOT be linted is declared in `ruff.toml` under `extend-exclude`,
# so every caller of ruff honours it, not just this script.
"${PYTHON}" -m ruff check .

# The formatter is policy, not documentation.
#
# `ruff.toml` grew a `[format]` stanza while only the files that happened to
# contain a long line were ever formatted -- so the tree was half managed and
# nothing detected the split. The remaining files are formatted now, and this
# keeps them that way: without it, the next `ruff format` on an untouched file
# drags an unrelated reformat into someone's diff.
"${PYTHON}" -m ruff format --check .

# Presto maps the repository root directly onto the `presto` package via
# `package-dir = { "presto" = "." }`. Expose the checkout as `presto/` inside
# a temporary search root so `ty` resolves both `presto.*` and relative `..*`
# imports regardless of the checkout directory name, without placing the parent
# directory (and unrelated sibling checkouts) on the module search path.
TY_ROOT="$(mktemp -d)"
trap 'rm -rf "${TY_ROOT}"' EXIT
ln -s "${REPO_ROOT}" "${TY_ROOT}/presto"

TY_ARGS=()
while IFS= read -r target; do
  TY_ARGS+=("${TY_ROOT}/presto/${target}")
done < <("${PYTHON}" - "${REPO_ROOT}/pyproject.toml" "${TY_ROOT}/ty.toml" <<'PY'
from importlib.util import find_spec
import json
import pathlib
import sys

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - Python < 3.11
    from pip._vendor import tomli as tomllib

pyproject_path = pathlib.Path(sys.argv[1])
ty_toml_path = pathlib.Path(sys.argv[2])
# Setuptools editable installs can use an import hook that ty cannot follow.
# Expose only the package selected by this interpreter in the temporary root.
hitlist = find_spec("hitlist")
if hitlist and hitlist.origin and hitlist.submodule_search_locations:
    package = pathlib.Path(hitlist.origin).parent
    if str(package.parent) not in sys.path:
        (ty_toml_path.parent / "hitlist").symlink_to(package, target_is_directory=True)

cfg = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
ty_cfg = cfg.get("tool", {}).get("ty", {})
env_cfg = dict(ty_cfg.get("environment", {}))
rules_cfg = dict(ty_cfg.get("rules", {}))
includes = list(ty_cfg.get("src", {}).get("include", []))

def _toml_val(val):
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str):
        return json.dumps(val)
    if isinstance(val, list):
        return "[" + ", ".join(_toml_val(x) for x in val) + "]"
    raise TypeError(f"Unsupported ty config value: {val!r}")

lines = ["[environment]", 'root = ["."]']
for key, val in env_cfg.items():
    if key == "root":
        continue
    lines.append(f"{key} = {_toml_val(val)}")
if rules_cfg:
    lines.append("")
    lines.append("[rules]")
    for key, val in rules_cfg.items():
        lines.append(f"{key} = {_toml_val(val)}")
ty_toml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

for item in includes:
    print(item)
PY
)

"${PYTHON}" -m ty check \
  --project "${TY_ROOT}" \
  --config-file "${TY_ROOT}/ty.toml" \
  --error-on-warning \
  --python "${PYTHON_EXE}" \
  "${TY_ARGS[@]}"
