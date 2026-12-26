"""Rebuild the array processing extension for the active Python environment."""

from Cython.Build import cythonize
import numpy
from setuptools import Extension, setup

setup(
    name="dash-motion",
    packages=["advgen"],
    ext_modules=cythonize(
        [
            Extension(
                "advgen.utils_cython",
                ["advgen/utils_cython.pyx"],
                include_dirs=[numpy.get_include()],
                define_macros=[("NPY_NO_DEPRECATED_API", "NPY_1_7_API_VERSION")],
            )
        ],
        build_dir="build",
    ),
)
