#!/bin/bash
set -eu
cd "$(dirname "$0")"
unset PYTHONPATH
sha256sum -c checksums.txt
git -C INTACT-JEPA diff --exit-code HEAD -- jepa.py
env/bin/python - <<'PY'
from pusht_model import ROOT,build,jepa,prepare
import torch,numpy as np
from torch.nn.attention import sdpa_kernel,SDPBackend
assert (ROOT/'INTACT-JEPA/jepa.py').samefile(jepa.__file__)
m=build(jepa.JEPA,'cuda')
x=prepare(np.load(ROOT/'pusht_frames.npy'),'cuda')
with torch.inference_mode(),sdpa_kernel(SDPBackend.MATH):
    plan=m.get_action(dict(pixels=x[:1,None],goal=x[1:,None],action=x.new_zeros(1,1,10)),horizon=5)
np.testing.assert_array_equal(plan.cpu().numpy(),np.load(ROOT/'original-plan.npy'))
print(torch.cuda.get_device_name(), 'original plan verified',plan.shape)
PY
