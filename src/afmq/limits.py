"""Resource limits for shared laptops: import BEFORE numpy/scipy/torch.

Caps BLAS/OpenMP threads (default 2, override with AFMQ_THREADS) and lowers
process priority (BelowNormal on Windows, nice +10 on POSIX).
"""
import os
import sys

N = os.environ.get("AFMQ_THREADS", "2")
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, N)


def lower_priority():
    try:
        if sys.platform == "win32":
            import ctypes
            k = ctypes.windll.kernel32
            k.SetPriorityClass(k.GetCurrentProcess(), 0x00004000)  # BELOW_NORMAL
        else:
            os.nice(10)
    except Exception:
        pass


lower_priority()
