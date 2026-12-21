# ====== 限制BLAS线程数，防止大图OOM ======
import os as _os
for _e in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
           'NUMEXPR_NUM_THREADS']:
    _os.environ.setdefault(_e, '1')

from src.main import main

if __name__ == "__main__":
    main()