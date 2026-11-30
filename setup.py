import os

from Cython.Build import cythonize
from setuptools import Extension, setup

setup(
    ext_modules=cythonize(
        [
            Extension(
                "recue._tree",
                sources=["recue/_tree.pyx"],
                depends=["recue/csrc/tree.cpp"],
                include_dirs=["recue"],
                language="c++",
                extra_compile_args=["-std=c++17", "-O2"],
            )
        ],
        compiler_directives={"language_level": "3"},
        build_dir=os.environ.get("RECUE_BUILD_DIR", "build/cython"),
    )
)
