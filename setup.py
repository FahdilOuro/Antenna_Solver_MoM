import os

from setuptools import setup, Extension

# Metadata, dependencies and package discovery are in pyproject.toml; this file
# only adds the optional Cython extension modules, which pyproject.toml cannot
# declare.

# Optional Cython acceleration layer.
#
# Every .pyx file in harmolab/rwg/cython_rwg/ is compiled as an extension module
# (e.g. harmolab/rwg/cython_rwg/kernel.pyx -> harmolab.rwg.cython_rwg.kernel).
# That folder does not exist yet, and nothing in the solver depends on it, so
# the package installs as pure Python and Cython is only needed once .pyx files
# are added:
#     python setup.py build_ext --inplace
cython_dir = os.path.join("harmolab", "rwg", "cython_rwg")
pyx_files = sorted(f for f in os.listdir(cython_dir) if f.endswith(".pyx")) if os.path.isdir(cython_dir) else []

ext_modules = []
if pyx_files:
    import numpy as np
    from Cython.Build import cythonize

    ext_modules = cythonize(
        [
            Extension(
                "harmolab.rwg.cython_rwg." + f[:-4],
                [os.path.join(cython_dir, f)],
                include_dirs=[np.get_include()],
            )
            for f in pyx_files
        ],
        compiler_directives={"language_level": "3"},
    )

setup(ext_modules=ext_modules)
