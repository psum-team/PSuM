#!/bin/bash
set -e

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)

ROOT=$(cd -- "${SCRIPT_DIR}/.." &> /dev/null && pwd)
VENV_PATH="${ROOT}/.pypsum_venv"

echo "Target VENV path: $VENV_PATH"

if [ ! -d "$VENV_PATH" ] || [ ! -f "$VENV_PATH/bin/activate" ]; then
    echo "Creating virtual environment..."
    rm -rf "$VENV_PATH"
    if ! python3 -m venv "$VENV_PATH" 2>/dev/null || [ ! -f "$VENV_PATH/bin/activate" ]; then
        rm -rf "$VENV_PATH"
        echo "python3 -m venv unavailable (missing python3-venv / ensurepip). Trying virtualenv..."
        if command -v virtualenv >/dev/null 2>&1; then
            virtualenv "$VENV_PATH" || { echo "Build Failed: cannot create virtual environment"; exit 1; }
        else
            echo "Build Failed: no usable venv. Install one of:" >&2
            echo "  sudo apt install python3-venv   # or:  pip install --user virtualenv" >&2
            exit 1
        fi
    fi
fi

# the environment of the tree, when the tree has one: where the compilers and the runtime's
# own dependencies are (the root build.sh loads it before it comes here)
if [ -f "${ROOT}/env_load.sh" ]; then
    source "${ROOT}/env_load.sh"
fi

source "$VENV_PATH/bin/activate"

echo "Installing dependencies..."
pip install --upgrade pip
pip install pybind11 numpy

# ---- MasFile: the mas-file extension ----
PY_SUFFIX=$(python3-config --extension-suffix)
PY_INCLUDES=$(python3 -m pybind11 --includes)
PY_INCLUDES=${PY_INCLUDES//\'/}

BUILD_BIN_DIR="${SCRIPT_DIR}/bin"
mkdir -p "$BUILD_BIN_DIR"

echo "Compiling mas_file_py${PY_SUFFIX}..."

if g++ -O3 -Wall -shared -std=c++20 -fPIC \
    ${PY_INCLUDES} \
    "${SCRIPT_DIR}/serialization/mas_file_py.cpp" \
    -o "${BUILD_BIN_DIR}/mas_file_py${PY_SUFFIX}" \
    -lreadline \
    -I"${SCRIPT_DIR}/serialization/" \
    -I"${ROOT}/"; then
    echo "Compiled: ${BUILD_BIN_DIR}/mas_file_py${PY_SUFFIX}"
else
    echo "Build Failed: g++ compilation error"
    exit 1
fi

# ---- pypsum into the venv ----
pip install -e "${SCRIPT_DIR}"

# ---- the part built on the runtime: wanted, and there? ----
# the switch as make reads it (the environment, config.mk, config.mk.local): pypsum reads it the
# same way where it is imported, so what is built and what is loaded agree
USE_RUNTIME_PYTHON="$(make -s -C "${ROOT}/test/pypsum" print-use-runtime-python)"
echo "USE_RUNTIME_PYTHON = ${USE_RUNTIME_PYTHON}"
case "${USE_RUNTIME_PYTHON}" in 0|n|no|off) USE_RUNTIME_PYTHON=0 ;; *) USE_RUNTIME_PYTHON=1 ;; esac

if [ "${USE_RUNTIME_PYTHON}" != "0" ] && [ ! -f "${ROOT}/runtime/bin/psumrt.so" ]; then
    echo "Build Failed: USE_RUNTIME_PYTHON is ${USE_RUNTIME_PYTHON}, and the runtime library is not built:"
    echo "            ${ROOT}/runtime/bin/psumrt.so"
    echo "            build it first (USE_RUNTIME=1 at the root build.sh, or make in runtime/),"
    echo "            or set USE_RUNTIME_PYTHON to 0: pypsum is then MasFile only."
    exit 1
fi

# ---- what import pypsum gives, in the venv ----
echo "Checking import pypsum in the venv..."
python3 - <<'PY'
import sys
import pypsum
print("MasFile:             ", "ok" if pypsum.MasFile else "missing")
if not pypsum._runtime_python():
    print("the runtime part:     not loaded (USE_RUNTIME_PYTHON is 0)")
    sys.exit(0)
try:
    sim = pypsum.Engine()
except ImportError as why:
    print("the runtime part:     NOT loaded:", why)
    sys.exit(1)
print("the runtime part:     ok; the engine works on:", sim.queue_info()["device"])
PY

if [ -f "${BUILD_BIN_DIR}/mas_file_py${PY_SUFFIX}" ]; then
    echo "Success: ${BUILD_BIN_DIR}/mas_file_py${PY_SUFFIX}; activate ${VENV_PATH} and: import pypsum"
else
    echo "Build Failed: extension module not found"
    exit 1
fi
