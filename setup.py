from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='flash_attn_custom', # 这是你 import 时的包名
    ext_modules=[
        CUDAExtension(
            name='flash_attn_custom_cuda', 
            sources=['flash_attn.cu'],
            extra_compile_args={'cxx': ['-O3'], 'nvcc': ['-O3', '--use_fast_math']}
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)