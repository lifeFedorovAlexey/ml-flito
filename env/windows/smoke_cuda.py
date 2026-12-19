import json
import sys

import torch

assert sys.platform == "win32", sys.platform
assert sys.version_info[:2] == (3, 11), sys.version
assert torch.__version__.split("+")[0] == "2.9.1", torch.__version__
assert torch.version.cuda == "12.8", torch.version.cuda
assert torch.cuda.is_available(), "CUDA device not available"
device = torch.device("cuda:0")
a = torch.arange(16, dtype=torch.float32, device=device).reshape(4, 4)
actual = a @ a.T
expected = a.cpu() @ a.cpu().T
torch.cuda.synchronize()
torch.testing.assert_close(actual.cpu(), expected)
print(json.dumps({"python": sys.version.split()[0], "torch": torch.__version__,
                  "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0),
                  "compute_capability": torch.cuda.get_device_capability(0),
                  "total_vram_bytes": torch.cuda.get_device_properties(0).total_memory,
                  "gpu_matmul": "PASS"}))
