#!/usr/bin/env bash
# Run in a new output directory. Requires CixBuilder 6.1.3407.2, graphviz, Python 3.10.
set -euo pipefail
root=$(realpath "$1")
repo=$(cd "$(dirname "$0")/.." && pwd)
sdk=$(python -c 'import AIPUBuilder, pathlib;print(pathlib.Path(AIPUBuilder.__file__).parent)')
export LD_LIBRARY_PATH="$sdk/simulator-lib:$sdk/_C:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
for name in earth void site; do
    mkdir -p "$root/results"
    if [[ -e "$root/results/$name" ]]; then echo "Use a fresh output directory"; exit 1; fi
    cp -rT "$root/inputs/$name" "$root/results/$name"
    cd "$root/results/$name"
    cixbuild build.cfg >build.log 2>&1
    test -s "$name.cix"
    python - "$name" >estimate.log 2>&1 <<'PY'
import glob,sys,os
from AIPUBuilder.CGBuilder import caipurun
from AIPUBuilder._C._tools import aipuestimator
ir,=glob.glob('out/*/'+sys.argv[1]+'_quant.txt')
sys.exit(aipuestimator(['aipuestimator',ir,'--target','X2_1204MP3','--svg',os.path.abspath('estimate.svg')]))
PY
    python "$repo/src/orion_sim.py" . 0 1 >simulation.log 2>&1
    mkdir -p "video/$name"
    cp "$name.cix" video/test.npy "video/$name/"
    cd "video/$name"
    python "$repo/src/orion_sim.py" . 0 >video.log 2>&1
    cp sim.json sim-0.npy ../
done
