# Sourced by Pixi when it activates the linux-64 default environment (see
# [target.linux-64.activation] in pixi.toml). NVIDIA's wheels unpack into the
# environment's site-packages.
CYTNX_SITE_PACKAGES="$(echo "$CONDA_PREFIX"/lib/python3.*/site-packages)"
export CYTNX_SITE_PACKAGES
export CUDA_HOME="$CYTNX_SITE_PACKAGES/nvidia/cu13"
export CUDAToolkit_ROOT="$CYTNX_SITE_PACKAGES/nvidia/cu13"
export CUDACXX="$CYTNX_SITE_PACKAGES/nvidia/cu13/bin/nvcc"
export CUTENSOR_ROOT="$CYTNX_SITE_PACKAGES/cutensor"
export CUQUANTUM_ROOT="$CYTNX_SITE_PACKAGES/cuquantum"
