"""Word embedding without the redundant work around it (llada-v1-embed-fast, presets cs42 / cs43).

install_ids_t():  LanguageModelEmbedding looks up [b, s] ids and then copies the [b, s, h] output to the [s, b, h]
    layout the decoder uses (embeddings.transpose(0, 1).contiguous(), ~0.25 ms per micro-batch at MBS 3 x 8192),
    and its backward copies the gradient back (~0.29 ms). Looking up the transposed ids gives [s, b, h] directly.
    Only for the plain case (no position / tokentype embeddings, no sequence parallel, no MuP scale, no fp32 residual);
    anything else calls the original forward.

install_sparse_wgrad(mask_token_id):  Megatron's EmbeddingWithGradAccumulationFusion adds only the occurring rows
    into main_grad, but only for <= 8192 tokens (one Triton program sorts them, to match PyTorch bit for bit). At
    24576 tokens per micro-batch it falls back to embedding_dense_backward (1 GB dense bf16 gradient: zero-fill,
    sort, scatter) + main_grad.add_ over the whole [vocab, h] table, ~2.3 ms per micro-batch. Here, above that size:
      * the [MASK] token (about half of all positions in MDLM) gets one row sum (mask-indicator @ grad, cuBLAS),
      * every other position atomically adds its gradient row into main_grad (fp32 / bf16 red.add), skipping [MASK].
    Not bit-identical to the dense path: per-row adds land in main_grad in fp32 (or bf16) without the dense path's
    intermediate bf16 rounding of the per-token sum, in nondeterministic order.
"""

import torch
import triton
import triton.language as tl

stats = {"ids_t": 0, "ids_t_fallback": 0, "sparse": 0}


def install_ids_t() -> None:
    from megatron.core.models.common.embeddings.language_model_embedding import LanguageModelEmbedding

    orig = LanguageModelEmbedding.forward

    def forward(self, input_ids, position_ids, tokentype_ids=None):
        c = self.config
        if (self.add_position_embedding or self.reduce_scatter_embeddings or tokentype_ids is not None
                or self.tokentype_embeddings is not None or c.sequence_parallel or c.fp32_residual_connection
                or (getattr(c, "use_mup", False) and getattr(c, "mup_embedding_mult", 1.0) != 1.0)):
            stats["ids_t_fallback"] += 1
            return orig(self, input_ids, position_ids, tokentype_ids)
        if stats["ids_t"] == 0:
            print(f"[embed_fast] embedding lookup on transposed ids active (ids {tuple(input_ids.shape)})", flush=True)
        stats["ids_t"] += 1
        emb = self.word_embeddings(input_ids.t().contiguous())  # [s, b, h], no layout copy
        return self.embedding_dropout(emb)

    LanguageModelEmbedding.forward = forward


@triton.jit
def _scatter_add_rows_kernel(ids_ptr, g_ptr, mg_ptr, N, H, g_stride, mg_stride, SKIP,
                             ROWS: tl.constexpr, BLOCK_H: tl.constexpr):
    cols = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    cmask = cols < H
    for r in tl.static_range(ROWS):
        i = tl.program_id(0) * ROWS + r
        if i < N:
            tok = tl.load(ids_ptr + i).to(tl.int64)
            if tok != SKIP:
                v = tl.load(g_ptr + i.to(tl.int64) * g_stride + cols, mask=cmask, other=0.0)
                tl.atomic_add(mg_ptr + tok * mg_stride + cols, v.to(mg_ptr.dtype.element_ty), mask=cmask,
                              sem="relaxed")


def sparse_accumulate(ids, grad, main_grad, skip_token):
    """main_grad[ids[i]] += grad[i] for every position i (ids and grad in the same order)."""
    H = grad.shape[-1]
    g = grad.reshape(-1, H)
    if g.stride(-1) != 1:
        g = g.contiguous()
    ids_f = ids.reshape(-1)
    N = ids_f.numel()
    if 0 <= skip_token < main_grad.shape[0]:
        w = (ids_f == skip_token).to(g.dtype).unsqueeze(0)  # [1, N]
        main_grad[skip_token].add_((w @ g).reshape(H).to(main_grad.dtype))
    ROWS, BLOCK_H = 4, 1024
    _scatter_add_rows_kernel[(triton.cdiv(N, ROWS), triton.cdiv(H, BLOCK_H))](
        ids_f, g, main_grad, N, H, g.stride(0), main_grad.stride(0), skip_token, ROWS=ROWS, BLOCK_H=BLOCK_H,
        num_warps=4)


def install_sparse_wgrad(mask_token_id: int) -> None:
    import megatron.core.fusions.fused_embedding_wgrad as fe

    orig_can, orig_acc = fe.can_accumulate_embedding_wgrad, fe.accumulate_embedding_wgrad

    def big(ids, grad, main_grad):
        return (ids.numel() > fe.MAX_TOKENS and ids.is_cuda and grad.is_cuda and main_grad.is_cuda
                and ids.dtype in (torch.int32, torch.int64) and grad.dtype in (torch.bfloat16, torch.float32)
                and main_grad.dtype in (torch.bfloat16, torch.float32) and main_grad.dim() == 2
                and main_grad.stride(-1) == 1 and grad.shape[-1] == main_grad.shape[1]
                and ids.numel() * grad.shape[-1] == grad.numel())

    def can(ids, grad, main_grad):
        return big(ids, grad, main_grad) or orig_can(ids, grad, main_grad)

    def acc(ids, grad, main_grad):
        if not big(ids, grad, main_grad):
            return orig_acc(ids, grad, main_grad)
        if stats["sparse"] == 0:
            print(f"[embed_fast] sparse embedding wgrad active ({ids.numel()} tokens, main_grad {main_grad.dtype}, "
                  f"[MASK] {mask_token_id} as one row sum)", flush=True)
        stats["sparse"] += 1
        sparse_accumulate(ids, grad, main_grad, mask_token_id)

    fe.can_accumulate_embedding_wgrad = can
    fe.accumulate_embedding_wgrad = acc
