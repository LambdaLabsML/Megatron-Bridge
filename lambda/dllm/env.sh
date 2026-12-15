# Source inside the NeMo container. Puts our Megatron-Bridge main + pinned Megatron-LM ahead of the container's copies.
export ROOT=/data/dj-dllms-optimization
export MB=$ROOT/Megatron-Bridge-v0.7.1   # matches NeMo 26.10.01: Bridge 7139acb93 code, MCore 0a558ef7f
export PYTHONPATH=$MB/src:$MB/3rdparty/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}
export HOME=$ROOT/cache/home
export XDG_CACHE_HOME=$ROOT/cache/xdg
export HF_HOME=$ROOT/hf
export UV_CACHE_DIR=$ROOT/cache/uv
export TRITON_CACHE_DIR=$ROOT/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$ROOT/cache/inductor
mkdir -p $HOME $XDG_CACHE_HOME $HF_HOME $UV_CACHE_DIR $TRITON_CACHE_DIR $TORCHINDUCTOR_CACHE_DIR
