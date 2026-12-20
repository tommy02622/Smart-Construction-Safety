"""Run the payload of a packaged .cix through the X2 functional simulator, Linux x86-64."""

import argparse
import json
import subprocess
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np


def run(folder, samples):
    import AIPUBuilder
    from AIPUBuilder.core import set_simulator
    from AIPUBuilder.driver import AIPUJob, AIPUModel

    sdk = Path(AIPUBuilder.__file__).parent
    set_simulator(str(sdk / "simulator-lib/libaipu_simulator_x2.so"))
    name = folder.name
    model = folder / (name + ".cix")
    blob = folder / "unpacked.bin"
    if blob.exists():
        raise FileExistsError(blob)
    subprocess.run([str(sdk / "cixpack"), str(model), str(blob), "0", "0"], check=True)
    payload = blob.read_bytes()
    if not payload.startswith(b"\x7fELF") or payload not in model.read_bytes():
        raise ValueError("CIX payload mismatch")
    m = AIPUModel(str(blob))
    if str(m.inputs[0].dtype) != "uint8" or str(m.outputs[0].dtype) != "float16":
        raise ValueError("check quantized IR types")
    j = AIPUJob(m)
    data = np.load(folder / "test.npy", mmap_mode="r")
    report = dict(
        cix=sha256(model.read_bytes()).hexdigest(), graph=sha256(payload).hexdigest(), samples=[]
    )
    for i in samples:
        t = m.inputs[0]
        x = np.rint(data[i] * 255).astype(np.uint8).ravel()
        t.set_numpy(x)
        s = perf_counter()
        y = j.run([t])
        seconds = perf_counter() - s
        out = y[0].numpy().astype(np.float32)
        if not np.isfinite(out).all():
            raise ValueError("non-finite output")
        np.save(folder / f"sim-{i}.npy", out)
        report["samples"].append(
            dict(index=i, seconds=seconds, input_sha256=sha256(x.tobytes()).hexdigest(), values=out.size)
        )
        (folder / "sim.json").write_text(json.dumps(report, indent=2))
        print(name, i, seconds, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    a = p.parse_args()
    run(a.folder.resolve(), a.indices)
