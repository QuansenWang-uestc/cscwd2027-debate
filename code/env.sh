# Source this file before running any job of this paper.
export ROOT=/home/zyc/auto/research/2026-11-19_cscwd27_debate
export PY=/home/zyc/auto/research/2026-11-05_baseline_audit/baseline_reproduction/.venv/bin/python
export CPY=/home/zyc/auto/research/_shared/venv/bin/python
export HF_HOME=/home/zyc/workspace/cache/huggingface
export HF_HUB_OFFLINE=1
export PYTHONPATH=$ROOT/code/.pydeps_vllm:$ROOT/code/.pydeps_vllm/nvidia_cutlass_dsl/dsl_packages
export VLLM_CACHE_ROOT=$ROOT/code/cache/vllm
export TRITON_CACHE_DIR=$ROOT/code/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$ROOT/code/cache/inductor
export XDG_CACHE_HOME=$ROOT/code/cache/xdg
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 TORCH_NUM_THREADS=6
export CC=$ROOT/code/bin/cc
export PATH=$ROOT/code/bin:$PATH
export ZIG_GLOBAL_CACHE_DIR=$ROOT/code/cache/zig
export ZIG_LOCAL_CACHE_DIR=$ROOT/code/cache/zig
alias cpy="env -u PYTHONPATH nice -n 10 $CPY"
