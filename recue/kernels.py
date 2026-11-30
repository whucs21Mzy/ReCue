"""GPU source matching, candidate scoring, and history updates."""

import triton
import triton.language as tl


@triton.jit
def score_sources(
    root_ptr,
    query,
    previous,
    embeddings,
    ids,
    cursor,
    embedding_weight,
    global_index,
    global_previous,
    scores,
    source_ids,
    H: tl.constexpr,
    BANK: tl.constexpr,
    GP: tl.constexpr,
    D: tl.constexpr,
):
    """Score local/frozen sources by context cosine + root embedding cosine."""
    source = tl.program_id(0)
    root = tl.load(root_ptr).to(tl.int32)
    d = tl.arange(0, D)
    q = tl.load(query + d, d < H, 0).to(tl.float32)
    qnorm = tl.maximum(tl.sqrt(tl.sum(q * q, 0)), 1e-12)
    if source >= BANK:
        row = tl.load(global_index + root * GP + source - BANK).to(tl.int32)
        before = tl.load(global_previous + tl.maximum(row, 0) * H + d, (d < H) & (row >= 0), 0)
        token = tl.where(row >= 0, root, -1)
        token_score = tl.full((), 1.0, tl.float32)
        age = source
    else:
        before = tl.load(previous + source * H + d, d < H, 0)
        token = tl.load(ids + source).to(tl.int32)
        se = tl.load(embeddings + source * H + d, d < H, 0)
        re = tl.load(embedding_weight + root * H + d, d < H, 0).to(tl.float32)
        norm = tl.maximum(tl.sqrt(tl.sum(re * re, 0)), 1e-12)
        token_score = tl.sum(se * (re / norm), 0)
        age = (tl.load(cursor) - 1 - source + 2 * BANK) % BANK
    context = tl.sum(before * (q / qnorm), 0)
    tl.store(scores + source, context + token_score - age * 1e-07)
    tl.store(source_ids + source, token)


@triton.jit
def choose_source(
    root_ptr,
    scores,
    source_ids,
    global_index,
    code_ptr,
    BANK: tl.constexpr,
    GP: tl.constexpr,
    WIDTH: tl.constexpr,
    N: tl.constexpr,
):
    """Prefer exact-root matches, then select the highest similarity score.

    The output encodes a local slot as >=0, a frozen slot as -(index+1), or
    no source as 2147483647 (INT32_MAX). The scoring kernels decode
    this scalar without copying the selection to the CPU.
    """
    root = tl.load(root_ptr).to(tl.int32)
    n = tl.arange(0, N)
    ids = tl.load(source_ids + n, n < WIDTH, -1)
    valid = (n < WIDTH) & (ids >= 0)
    same = (ids == root) & valid
    has_same = tl.sum(same.to(tl.int32), 0) > 0
    values = tl.load(scores + n, n < WIDTH, -float("inf"))
    values = tl.where(valid & (~has_same | same), values, -float("inf"))
    chosen = tl.argmax(values, 0)
    if chosen >= BANK:
        row = tl.load(global_index + root * GP + chosen - BANK).to(tl.int32)
        code = -(row + 1)
    else:
        code = chosen.to(tl.int32)
    tl.store(code_ptr, tl.where(tl.max(values, 0) > -float("inf"), code, 2147483647))


@triton.jit
def make_features(root_ptr, query, embedding, features, H: tl.constexpr, D: tl.constexpr):
    """Write [RMS(q), RMS(E(root))], the head's 2H-dimensional input."""
    d = tl.arange(0, D)
    root = tl.load(root_ptr).to(tl.int32)
    q = tl.load(query + d, d < H, 0).to(tl.float32)
    er = tl.load(embedding + root * H + d, d < H, 0).to(tl.float32)
    q /= tl.maximum(tl.sqrt(tl.sum(q * q, 0) / H), 1e-12)
    er /= tl.maximum(tl.sqrt(tl.sum(er * er, 0) / H), 1e-12)
    tl.store(features + d, q, d < H)
    tl.store(features + H + d, er, d < H)


@triton.jit
def apply_transition(
    query,
    root_ptr,
    code_ptr,
    tokens,
    deltas,
    state,
    counter,
    H: tl.constexpr,
    BANK: tl.constexpr,
    D: tl.constexpr,
):
    """Replace the head state only for a private source with the current root.

    Frozen, missing and different-token sources retain the original head state.
    """
    code = tl.load(code_ptr)
    if (code >= 0) & (code < BANK):
        if tl.load(tokens + code) == tl.load(root_ptr):
            d = tl.arange(0, D)
            q = tl.load(query + d, d < H, 0).to(tl.float32)
            change = tl.load(deltas + code * H + d, d < H, 0)
            tl.store(state + d, q + change, d < H)
            tl.atomic_add(counter, 1)


@triton.jit
def project(
    state,
    bonus,
    code_ptr,
    private_pools,
    global_pools,
    head,
    scores,
    ids,
    H: tl.constexpr,
    GLOBAL_STRIDE: tl.constexpr,
    D: tl.constexpr,
):
    """Read Wz only for bonus128 + source128; do not project the full vocabulary."""
    column = tl.program_id(0)
    rank = column % 128
    if column < 128:
        token = tl.load(bonus + rank)
    else:
        code = tl.load(code_ptr)
        if code == 2147483647:
            token = tl.load(bonus + rank)
        elif code < 0:
            token = tl.load(global_pools + (-code - 1) * GLOBAL_STRIDE + rank)
        else:
            token = tl.load(private_pools + code * 128 + rank)
    d = tl.arange(0, D)
    value = tl.load(state + d, d < H, 0).to(tl.float32)
    weight = tl.load(head + token * H + d, d < H, 0).to(tl.float32)
    tl.store(scores + column, tl.sum(value * weight, 0))
    tl.store(ids + column, token)


@triton.jit
def top8(scores, ids, packed):
    """Sort 256 scores deterministically and return 8 IDs; merging deduplicates."""
    rank = tl.arange(0, 256)
    values = tl.load(scores + rank)
    bits = values.to(tl.uint32, bitcast=True)
    bits = tl.where(values == 0.0, 0, bits).to(tl.uint32)
    ascending = tl.where(bits & 2147483648 != 0, ~bits, bits ^ 2147483648)
    keys = ascending.to(tl.uint64) << 32 | (255 - rank).to(tl.uint64)
    ordered = tl.sort(keys, descending=True)
    indices = (255 - (ordered & 4294967295)).to(tl.int32)
    candidates = tl.load(ids + indices)
    tl.store(packed + rank, candidates, rank < 8)


@triton.jit
def store_verified(
    ids,
    previous,
    embeddings,
    pools,
    tokens,
    hidden,
    parents,
    query,
    weight,
    after_pools,
    cursor,
    H: tl.constexpr,
    BANK: tl.constexpr,
    D: tl.constexpr,
    TEXT_LIMIT: tl.constexpr,
    deltas,
):
    """Store normalized lookup keys and raw state increments from the real parent.

    For the tree root, the parent state is the previous accepted-prefix q.
    Other nodes use hidden[parent], not the preceding row in tree storage.
    """
    i = tl.program_id(0)
    d = tl.arange(0, D)
    token = tl.load(tokens + i).to(tl.int32)
    parent = tl.load(parents + i)
    if parent < 0:
        before = tl.load(query + d, d < H, 0).to(tl.float32)
    else:
        before = tl.load(hidden + parent * H + d, d < H, 0).to(tl.float32)
    valid = (token >= 0) & (token < TEXT_LIMIT)
    emb = tl.load(weight + tl.maximum(token, 0) * H + d, (d < H) & valid, 0).to(tl.float32)
    bn = tl.sqrt(tl.sum(before * before, 0)) + 1e-12
    en = tl.sqrt(tl.sum(emb * emb, 0)) + 1e-12
    row = (tl.load(cursor) + i) % BANK
    after = tl.load(hidden + i * H + d, d < H, 0).to(tl.float32)
    tl.store(deltas + row * H + d, after - before, d < H)
    tl.store(ids + row, tl.where(valid, token, -1))
    tl.store(previous + row * H + d, before / bn, d < H)
    tl.store(embeddings + row * H + d, emb / en, d < H)
    pool = tl.load(after_pools + i * 128 + d, d < 128, 0)
    tl.store(pools + row * 128 + d, pool, d < 128)


@triton.jit
def finish_verified(
    hidden,
    pools,
    query,
    bonus,
    cursor,
    control,
    H: tl.constexpr,
    D: tl.constexpr,
    BANK: tl.constexpr,
):
    """Advance the ring cursor and make the last accepted node the next query."""
    d = tl.arange(0, D)
    last = tl.load(control + 1)
    value = tl.load(hidden + last * H + d, d < H, 0)
    tl.store(query + d, value, d < H)
    candidate = tl.load(pools + last * 128 + d, d < 128, 0)
    tl.store(bonus + d, candidate, d < 128)
    tl.store(cursor, (tl.load(cursor) + tl.load(control)) % BANK)
