# Source inside the NeMo container. Puts our Megatron-Bridge main + pinned Megatron-LM ahead of the container's copies.
export ROOT=/data/dj-dllms-optimization
# MB = the Megatron-Bridge checkout to run (any git worktree of the fork; default = the main checkout).
export MB=${MB:-$ROOT/Megatron-Bridge-v0.7.1}   # v0.7.1 matches NeMo 26.10.01: Bridge 7139acb93 code
# Megatron-LM is never modified (Bridge AGENTS.md), so every worktree shares the main checkout's
# submodule at 0a558ef7f (= the container's MCore) instead of initialising its own.
export MCORE=${MCORE:-$ROOT/Megatron-Bridge-v0.7.1/3rdparty/Megatron-LM}
export PYTHONPATH=$MB/src:$MCORE${PYTHONPATH:+:$PYTHONPATH}
export HOME=$ROOT/cache/home
export XDG_CACHE_HOME=$ROOT/cache/xdg
export HF_HOME=$ROOT/hf
export UV_CACHE_DIR=$ROOT/cache/uv
export TRITON_CACHE_DIR=$ROOT/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor
mkdir -p $HOME $XDG_CACHE_HOME $HF_HOME $UV_CACHE_DIR $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR
