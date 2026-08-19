#!/usr/bin/env python3
import os
import numpy as np
from lens_surface_composite_core import run_surface_composite
run_surface_composite(["coupled", "fixed"][int(os.environ.get("SLURM_ARRAY_TASK_ID", "0"))], "lag-20to15_step05", np.arange(-20, 16, 5), False)
