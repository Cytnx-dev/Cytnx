# Sourced by Pixi when it activates the linux-64 default environment (see
# [target.linux-64.activation] in pixi.toml). NVIDIA's wheels unpack into the
# environment's site-packages. The interpreter is asked for the path, because an
# upgraded environment can keep the directory of an older Python version.
CYTNX_SITE_PACKAGES="$("$CONDA_PREFIX/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
export CYTNX_SITE_PACKAGES
export CUDA_HOME="$CYTNX_SITE_PACKAGES/nvidia/cu13"
export CUDAToolkit_ROOT="$CYTNX_SITE_PACKAGES/nvidia/cu13"
export CUDACXX="$CYTNX_SITE_PACKAGES/nvidia/cu13/bin/nvcc"
export CUTENSOR_ROOT="$CYTNX_SITE_PACKAGES/cutensor"
export CUQUANTUM_ROOT="$CYTNX_SITE_PACKAGES/cuquantum"
