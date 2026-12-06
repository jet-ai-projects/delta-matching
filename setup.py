import os
import sys

from setuptools import setup

if os.environ.get("DM_BUILD_SM100_ONLY") == "1":
    # SM100 kernels compile through CuTe at runtime.
    setup()
else:
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, os.path.join(here, "delta_matching"))
    import _buildcfg as B
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    B.write_build_info()  # Stamps the compiled sources and flags for kernel_version().
    B.clean_ldshared()  # Keep the build machine's RPATH out of the library.
    ext = CUDAExtension(
        name="delta_matching._C",
        sources=[os.path.relpath(source, here) for source in B.sources()],
        include_dirs=B.include_dirs(),
        extra_compile_args={"cxx": B.cxx_flags() + B.defines(), "nvcc": B.cuda_flags() + B.defines()},
    )
    setup(ext_modules=[ext], cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)})
