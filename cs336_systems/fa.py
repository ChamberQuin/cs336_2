import math

from einops import einsum, rearrange
import torch
from torch import Tensor
from jaxtyping import Float
import triton
import triton.language as tl


B_q = 16
B_k = 16

class PyTorchFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx,
        Q: Float[Tensor, " b q d"],
        K: Float[Tensor, " b k d"],
        V: Float[Tensor, " b k d"],
        is_causal=False,
    ):
        batch, n_q, d = Q.shape
        n_k = K.shape[1]

        t_q = n_q // B_q
        t_k = n_k // B_k

        Q = rearrange(Q, "... (t_q b_q) d -> ... t_q b_q d", t_q = t_q, b_q = B_q)
        K = rearrange(K, "... (t_k b_k) d -> ... t_k b_k d", t_k = t_k, b_k = B_k)
        V = rearrange(V, "... (t_k b_k) d -> ... t_k b_k d", t_k = t_k, b_k = B_k)

        L = torch.zeros((batch, t_q, B_q, ))
        O = torch.zeros((batch, t_q, B_q, d))

        for batch_idx in range(batch):
            for i in range(t_q):
                q_i = Q[batch_idx][i]

                l_i = torch.zeros((B_q,))
                o_i = torch.zeros((B_q, d))
                m_i = torch.full((B_q,), float('-inf'))
                for j in range(t_k):
                    k_j = K[batch_idx][j]
                    v_j = V[batch_idx][j]

                    attn_score = einsum(q_i, k_j, "q d, k d -> q k") / math.sqrt(d)

                    # TODO: test
                    if is_causal:
                        q_indices = torch.arange(0, B_q) + i * B_q
                        k_indices = torch.arange(0, B_k) + j * B_k
                        mask = q_indices.unsqueeze(1) >= k_indices.unsqueeze(0)
                        attn_score = attn_score.masked_fill(~mask, float('-1e6'))

                    row_max, _ = torch.max(attn_score, dim=1)
                    new_m = torch.maximum(m_i, row_max)
                    p = torch.exp(attn_score - new_m.unsqueeze(1))
                    scale_factor = torch.exp(m_i - new_m)
                    l_i = scale_factor * l_i + torch.sum(p, dim=1)
                    o_i = scale_factor.unsqueeze(1) * o_i + einsum(p, v_j, "q k, k d -> q d")
                    m_i = new_m
                o_i = o_i / l_i.unsqueeze(1)
                l_i = m_i + torch.log(l_i)
                O[batch_idx][i] = o_i
                L[batch_idx][i] = l_i

        O = rearrange(O, "... t_q b_q d -> ... (t_q b_q) d")
        L = rearrange(L, "... t_q b_q -> ... (t_q b_q)")

        ctx.is_causal = is_causal
        ctx.save_for_backward(Q, K, V, O, L)
        return O

    @torch.compile
    @staticmethod
    def backward(ctx, grad_output):
        Q, K, V, O, L = ctx.saved_tensors
        d_o: Tensor[Float, "b q d"] = grad_output

        batch, t_q, b_q, d = Q.shape
        t_k = K.shape[1]

        d_o = rearrange(d_o, "... (t_q b_q) d -> ... t_q b_q d", t_q=t_q, b_q=B_q)
        O = rearrange(O, "... (t_q b_q) d -> ... t_q b_q d", t_q=t_q, b_q=B_q)
        L = rearrange(L, "... (t_q b_q) -> ... t_q b_q", t_q=t_q, b_q=B_q)
        D = (O * d_o).sum(dim=-1)

        d_q = torch.zeros((batch, t_q, b_q, d))
        d_k = torch.zeros((batch, t_k, B_k, d))
        d_v = torch.zeros((batch, t_k, B_k, d))

        scale_factor = math.sqrt(d)

        for batch_idx in range(batch):
            for j in range(t_k):
                k_j = K[batch_idx][j]
                v_j = V[batch_idx][j]
                d_k_j = torch.zeros((B_k, d))
                d_v_j = torch.zeros((B_k, d))
                for i in range(t_q):
                    q_i = Q[batch_idx][i]
                    d_o_i = d_o[batch_idx][i]
                    l_i = L[batch_idx][i]
                    s_i = einsum(q_i, k_j, " ... q d, ... k d -> ... q k") / scale_factor
                    p_i = torch.exp(s_i - l_i.unsqueeze(1))
                    d_v_j = d_v_j + einsum(p_i, d_o_i, "b_q b_k, b_q d -> b_k d")
                    d_p_i = einsum(d_o_i, v_j, "b_q d, b_k d -> b_q b_k")
                    d_s_i = p_i * (d_p_i - D[batch_idx][i].unsqueeze(-1))
                    d_k_j = d_k_j + einsum(d_s_i, q_i, "b_q b_k, b_q d -> b_k d") / scale_factor
                d_k[batch_idx][j] = d_k[batch_idx][j] + d_k_j
                d_v[batch_idx][j] = d_v[batch_idx][j] + d_v_j

            for i in range(t_q):
                q_i = Q[batch_idx][i]
                d_o_i = d_o[batch_idx][i]
                d_q_i = torch.zeros((b_q, d))
                for j in range(t_k):
                    k_j = K[batch_idx][j]
                    v_j = V[batch_idx][j]
                    l_i = L[batch_idx][i]
                    s_i = einsum(q_i, k_j, " ... q d, ... k d -> ... q k") / scale_factor
                    p_i = torch.exp(s_i - l_i.unsqueeze(1))
                    d_p_i = einsum(d_o_i, v_j, "b_q d, b_k d -> b_q b_k")
                    d_s_i = p_i * (d_p_i - D[batch_idx][i].unsqueeze(-1))
                    d_q_i = d_q_i + einsum(d_s_i, k_j, "b_q b_k, b_k d -> b_q d") / scale_factor
                d_q[batch_idx][i] = d_q[batch_idx][i] + d_q_i

        d_q = rearrange(d_q, "... t_q b_q d -> ... (t_q b_q) d")
        d_k = rearrange(d_k, "... t_k b_k d -> ... (t_k b_k) d")
        d_v = rearrange(d_v, "... t_k b_k d -> ... (t_k b_k) d")
        return d_q, d_k, d_v, None

@triton.jit
def flash_fwd_kernel(
    Q_ptr, K_ptr, V_ptr,
    O_ptr, L_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_ob, stride_oq, stride_od,
    stride_lb, stride_lq,
    N_QUERIES, N_KEYS,
    scale,
    D: tl.constexpr,
    Q_TILE_SIZE: tl.constexpr,
    K_TILE_SIZE: tl.constexpr,
    is_causal: tl.constexpr,
):
    # Program indices
    query_tile_index = tl.program_id(0)
    batch_index = tl.program_id(1)

    # Offset each pointer with the corresponding batch index
    # multiplied with the batch stride for each tensor
    Q_block_ptr = tl.make_block_ptr(
        Q_ptr + batch_index * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(1, 0),
    )
    Q = tl.load(Q_block_ptr)

    t_k = N_KEYS // K_TILE_SIZE
    o_i = tl.zeros((Q_TILE_SIZE, D), dtype=tl.float32)
    l_i = tl.zeros((Q_TILE_SIZE,), dtype=tl.float32)
    m_i = tl.full((Q_TILE_SIZE,), float('-inf'), dtype=tl.float32)

    K_block_ptr = tl.make_block_ptr(
        K_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(0, 1),
    )
    V_block_ptr = tl.make_block_ptr(
        V_ptr + batch_index * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, D),
        order=(1, 0),
    )

    for j in range(t_k):
        K = tl.load(K_block_ptr)
        V = tl.load(V_block_ptr)
        attn_score = tl.dot(Q, tl.trans(K), allow_tf32=False) * scale

        if is_causal:
            q_indices = tl.arange(0, Q_TILE_SIZE) + query_tile_index * Q_TILE_SIZE
            k_indices = tl.arange(0, K_TILE_SIZE) + j * K_TILE_SIZE
            mask = q_indices[:,None] >= k_indices[None,:]
            attn_score = tl.where(mask, attn_score, float('-1e6'))

        row_max = tl.max(attn_score, axis=1)
        new_max = tl.maximum(m_i, row_max)
        p = tl.exp(attn_score - new_max[:,None])
        scale_factor = tl.exp(m_i - new_max)
        l_i = scale_factor * l_i + tl.sum(p, axis=1)
        p = p.to(V_block_ptr.type.element_ty)
        o_i = scale_factor[:,None] * o_i + tl.dot(p, V, allow_tf32=False)
        m_i = new_max

        K_block_ptr = K_block_ptr.advance((K_TILE_SIZE, 0))
        V_block_ptr = V_block_ptr.advance((K_TILE_SIZE, 0))

    o_i = o_i / l_i[:,None]
    l_i = m_i + tl.log(l_i)

    O_block_ptr = tl.make_block_ptr(
        O_ptr + batch_index * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_tile_index * Q_TILE_SIZE, 0),
        block_shape=(Q_TILE_SIZE, D),
        order=(0, 1)
    )
    L_block_ptr = tl.make_block_ptr(
        L_ptr + batch_index * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_tile_index * Q_TILE_SIZE,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,)
    ) 
    tl.store(O_block_ptr, o_i)
    tl.store(L_block_ptr, l_i)

@triton.jit
def flash_bwd_preprocess(
    O_ptr, dO_ptr, D_ptr,
    stride_ob, stride_oq, stride_od,
    stride_dob, stride_doq, stride_dod,
    stride_db, stride_dq,
    N_QUERIES, D: tl.constexpr, Q_TILE_SIZE: tl.constexpr, BLOCK_D: tl.constexpr,
):
    query_tile_idx = tl.program_id(axis=0)
    # 转 int64 避免计算偏移地址 batch_idx * stride_ob 时溢出
    batch_idx = tl.program_id(axis=1).to(tl.int64)
    query_start = query_tile_idx * Q_TILE_SIZE

    O_block_ptr = tl.make_block_ptr(
        base=O_ptr + batch_idx * stride_ob,
        shape=(N_QUERIES, D),
        strides=(stride_oq, stride_od),
        offsets=(query_start, 0),
        block_shape=(Q_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )
    dO_block_ptr = tl.make_block_ptr(
        base=dO_ptr + batch_idx * stride_dob,
        shape=(N_QUERIES, D),
        strides=(stride_doq, stride_dod),
        offsets=(query_start, 0),
        block_shape=(Q_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )
    D_block_ptr = tl.make_block_ptr(
        base=D_ptr + batch_idx * stride_db,
        shape=(N_QUERIES,),
        strides=(stride_dq,),
        offsets=(query_start,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,)
    )
    O = tl.load(O_block_ptr).to(tl.float32)
    dO = tl.load(dO_block_ptr).to(tl.float32)
    D_i = tl.sum(O * dO, axis=1)
    tl.store(D_block_ptr, D_i)

@triton.jit
def flash_bwd_dkv_kernel(
    Q_ptr, K_ptr, V_ptr, L_ptr, dO_ptr, D_ptr, 
    dK_ptr, dV_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_lb, stride_lq,
    stride_dob, stride_doq, stride_dod,
    stride_db, stride_dq,
    stride_dkb, stride_dkk, stride_dkd,
    stride_dvb, stride_dvk, stride_dvd,
    N_QUERIES: tl.constexpr, N_KEYS: tl.constexpr,
    scale, D: tl.constexpr, 
    Q_TILE_SIZE: tl.constexpr, K_TILE_SIZE: tl.constexpr, BLOCK_D: tl.constexpr,
    is_causal: tl.constexpr,
):
    # hold k/v fixed while Q/dO/L/D moved down the sequence
    key_tile_idx = tl.program_id(axis=0)
    batch_idx = tl.program_id(axis=1).to(tl.int64)
    key_start = key_tile_idx * K_TILE_SIZE

    K_block_ptr = tl.make_block_ptr(
        base=K_ptr + batch_idx * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(key_start, 0),
        block_shape=(K_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        base=V_ptr + batch_idx * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(key_start, 0),
        block_shape=(K_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )
    K = tl.load(K_block_ptr)
    V = tl.load(V_block_ptr)
    dK = tl.zeros((K_TILE_SIZE, BLOCK_D), dtype=tl.float32)
    dV = tl.zeros((K_TILE_SIZE, BLOCK_D), dtype=tl.float32)

    first_query = 0
    Q_block_ptr = tl.make_block_ptr(
        base=Q_ptr + batch_idx * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(first_query, 0),
        block_shape=(Q_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )
    dO_block_ptr = tl.make_block_ptr(
        base=dO_ptr + batch_idx * stride_dob,
        shape=(N_QUERIES, D),
        strides=(stride_doq, stride_dod),
        offsets=(first_query, 0),
        block_shape=(Q_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )
    L_block_ptr = tl.make_block_ptr(
        base=L_ptr + batch_idx * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(first_query,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )
    D_block_ptr = tl.make_block_ptr(
        base=D_ptr + batch_idx * stride_db,
        shape=(N_QUERIES,),
        strides=(stride_dq,),
        offsets=(first_query,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )
    
    for query_start in range(0, N_QUERIES, Q_TILE_SIZE):
        # q_indices = query_start + tl.arange(0, Q_TILE_SIZE)
        Q = tl.load(Q_block_ptr)
        dO = tl.load(dO_block_ptr)
        L = tl.load(L_block_ptr)
        Delta = tl.load(D_block_ptr)

        # rebuild the P tile and the gradient of the scaled scores
        S = tl.dot(Q, tl.trans(K)) * scale
        # TODO: is_causal
        # TODO: 尾掩码
        P = tl.exp(S - L[:, None]) # (q k) - (q, 1)
        dV = dV + tl.dot(tl.trans(P), dO) # (k d) + (q k, q d -> k d)
        dP = tl.dot(dO, tl.trans(V)) # (q d, k d -> q k)
        dS = P * (dP - Delta[:, None]) # (q k) * ((q k) - (q 1))
        dK = dK + tl.dot(tl.trans(dS), Q) * scale # (k d) + (q k, q d -> k d)

        Q_block_ptr = tl.advance(Q_block_ptr, (Q_TILE_SIZE, 0))
        dO_block_ptr = tl.advance(dO_block_ptr, (Q_TILE_SIZE, 0))
        L_block_ptr = tl.advance(L_block_ptr, (Q_TILE_SIZE,))
        D_block_ptr = tl.advance(D_block_ptr, (Q_TILE_SIZE,))

    dK_block_ptr = tl.make_block_ptr(
        base=dK_ptr + batch_idx * stride_dkb,
        shape=(N_KEYS, D),
        strides=(stride_dkk, stride_dkd),
        offsets=(key_start, 0),
        block_shape=(K_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )
    dV_block_ptr = tl.make_block_ptr(
        base=dV_ptr + batch_idx * stride_dvb,
        shape=(N_KEYS, D),
        strides=(stride_dvk, stride_dvd),
        offsets=(key_start, 0),
        block_shape=(K_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )
    tl.store(dK_block_ptr, dK.to(K.dtype))
    tl.store(dV_block_ptr, dV.to(V.dtype))

@triton.jit
def flash_bwd_dq_kernel(
    Q_ptr, K_ptr, V_ptr, L_ptr, dO_ptr, D_ptr, 
    dQ_ptr,
    stride_qb, stride_qq, stride_qd,
    stride_kb, stride_kk, stride_kd,
    stride_vb, stride_vk, stride_vd,
    stride_lb, stride_lq,
    stride_dob, stride_doq, stride_dod,
    stride_db, stride_dq,
    stride_dqb, stride_dqq, stride_dqd,
    N_QUERIES: tl.constexpr, N_KEYS: tl.constexpr,
    scale, D: tl.constexpr, 
    Q_TILE_SIZE: tl.constexpr, K_TILE_SIZE: tl.constexpr, BLOCK_D: tl.constexpr,
    is_causal: tl.constexpr,
):
    # Program indices
    query_tile_idx = tl.program_id(axis=0)
    batch_idx = tl.program_id(axis=1)
    query_start = query_tile_idx * Q_TILE_SIZE

    Q_block_ptr = tl.make_block_ptr(
        base=Q_ptr + batch_idx * stride_qb,
        shape=(N_QUERIES, D),
        strides=(stride_qq, stride_qd),
        offsets=(query_start, 0),
        block_shape=(Q_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )
    dO_block_ptr = tl.make_block_ptr(
        base=dO_ptr + batch_idx * stride_dob,
        shape=(N_QUERIES, D),
        strides=(stride_doq, stride_dod),
        offsets=(query_start, 0),
        block_shape=(Q_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )
    L_block_ptr = tl.make_block_ptr(
        base=L_ptr + batch_idx * stride_lb,
        shape=(N_QUERIES,),
        strides=(stride_lq,),
        offsets=(query_start,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,)
    )
    D_block_ptr = tl.make_block_ptr(
        base=D_ptr + batch_idx * stride_db,
        shape=(N_QUERIES,),
        strides=(stride_dq,),
        offsets=(query_start,),
        block_shape=(Q_TILE_SIZE,),
        order=(0,),
    )
    K_block_ptr = tl.make_block_ptr(
        base=K_ptr + batch_idx * stride_kb,
        shape=(N_KEYS, D),
        strides=(stride_kk, stride_kd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        base=V_ptr + batch_idx * stride_vb,
        shape=(N_KEYS, D),
        strides=(stride_vk, stride_vd),
        offsets=(0, 0),
        block_shape=(K_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )

    Q = tl.load(Q_block_ptr)
    dO = tl.load(dO_block_ptr)
    L = tl.load(L_block_ptr)
    Delta = tl.load(D_block_ptr)
    dQ = tl.zeros((Q_TILE_SIZE, BLOCK_D), dtype=tl.float32)

    for key_start in range(0, N_KEYS, K_TILE_SIZE):
        # k_indices = key_start + tl.arange(0, K_TILE_SIZE)
        K = tl.load(K_block_ptr)
        V = tl.load(V_block_ptr)

        # rebuild the P tile and the gradient of the scaled scores
        S = tl.dot(Q, tl.trans(K)) * scale # (q d, k d -> q k)
        P = tl.exp(S - L[:,None]) # (q k) - (q, 1)
        dP = tl.dot(dO, tl.trans(V)) # (q d, k d -> q k)
        dS = P * (dP - Delta[:,None]) # (q k) * ((q k) - (q 1))

        dQ = dQ + tl.dot(dS, K) * scale # (q d) + (q k, k d -> q d)

        K_block_ptr = tl.advance(K_block_ptr, (K_TILE_SIZE, 0))
        V_block_ptr = tl.advance(V_block_ptr, (K_TILE_SIZE, 0))

    dQ_block_ptr = tl.make_block_ptr(
        base=dQ_ptr + batch_idx * stride_dqb,
        shape=(N_QUERIES, D),
        strides=(stride_dqq, stride_dqd),
        offsets=(query_start, 0),
        block_shape=(Q_TILE_SIZE, BLOCK_D),
        order=(1, 0),
    )
    tl.store(dQ_block_ptr, dQ.to(Q.dtype))

class TritonFlashAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx,
        Q: Float[Tensor, " batch query d"],
        K: Float[Tensor, " batch key d"],
        V: Float[Tensor, " batch key d"],
        is_causal=False,
    ):
        batch, n_q, d = Q.shape
        n_k = K.shape[1]
        O = torch.empty_like(Q, device=Q.device)
        L = torch.empty(batch, n_q, device=Q.device)

        t_q = n_q // B_q
        grid = (t_q, batch)
        scale_d = 1.0 / math.sqrt(d)
        # each instance handles partial query data separately
        flash_fwd_kernel[grid](
            Q, K, V,
            O, L,
            Q.stride(0), Q.stride(1), Q.stride(2),
            K.stride(0), K.stride(1), K.stride(2),
            V.stride(0), V.stride(1), V.stride(2),
            O.stride(0), O.stride(1), O.stride(2),
            L.stride(0), L.stride(1),
            n_q, n_k,
            scale=scale_d, D=d, Q_TILE_SIZE=B_q, K_TILE_SIZE=B_k,
            is_causal=is_causal,
        )

        ctx.save_for_backward(Q, K, V, O, L)
        return O

    # todo: impl fa backward in triton
    @staticmethod
    def backward(ctx, grad_output):
        Q, K, V, O, L = ctx.saved_tensors
        dO = grad_output
        batch, n_q, d = Q.shape
        n_k = K.shape[1]
        scale_d = 1.0 / math.sqrt(d)
        # block dim，只影响 kernel 分块，不改变 tensor shape
        # 这版 triton 要求 block shape 每个维度都是 2 的幂，这版 tl.dot 要求 tile 最小尺寸 16。
        # block ptr shape 仍然是 (N_q, d)，但 block shape 是 (N_q, b_d)，读时补零，写时只写前 d 列。
        b_d = max(16, triton.next_power_of_2(d))
        grid_q = (triton.cdiv(n_q, B_q), batch)
        grid_k = (triton.cdiv(n_k, B_k), batch)

        # 不需要初始化，每个 program 算完自己的 tile 后，直接用 tl.store 覆盖，不用先清零。
        D = torch.empty((batch, n_q), device=Q.device, dtype=torch.float32)
        dQ = torch.empty_like(Q)
        dK = torch.empty_like(K)
        dV = torch.empty_like(V)

        with torch.cuda.device(Q.device):
            # 通过 triton grid 将 python 某层顺序执行（循环）变为并行执行（tiling）。
            # 关键分清哪些活能独立跑，哪些最后要加到一起。
            flash_bwd_preprocess[grid_q](
                O, dO, D,
                *O.stride(), *dO.stride(), *D.stride(),
                N_QUERIES=n_q, D=d, Q_TILE_SIZE=B_q, BLOCK_D=b_d,
            )
            flash_bwd_dkv_kernel[grid_k](
                Q, K, V, L, dO, D, 
                dK, dV,
                *Q.stride(), *K.stride(), *V.stride(), *L.stride(), *dO.stride(), *D.stride(), 
                *dK.stride(), *dV.stride(),
                N_QUERIES=n_q, N_KEYS=n_k,
                scale=scale_d, D=d,
                Q_TILE_SIZE=B_q, K_TILE_SIZE=B_k, BLOCK_D=b_d, 
                is_causal=False,
            )
            flash_bwd_dq_kernel[grid_q](
                Q, K, V, L, dO, D, 
                dQ, 
                *Q.stride(), *K.stride(), *V.stride(), *L.stride(), *dO.stride(), *D.stride(), 
                *dQ.stride(),
                N_QUERIES=n_q, N_KEYS=n_k,
                scale=scale_d, D=d,
                Q_TILE_SIZE=B_q, K_TILE_SIZE=B_k, BLOCK_D=b_d, 
                is_causal=False,
            )

        return (dQ, dK, dV, None)[:len(ctx.needs_input_grad)]