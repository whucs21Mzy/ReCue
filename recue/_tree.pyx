# distutils: language = c++
# cython: language_level=3

from libcpp.vector cimport vector
from libcpp cimport bool
import numpy as np

cdef extern from "csrc/tree.cpp":
    cdef cppclass DraftBufferCPP "DraftBuffer":
        vector[int] tree_candidates
        vector[int] position_ids
        vector[vector[int]] candidates
        vector[vector[int]] attn_mask
        vector[vector[int]] retrieve_indices

    cdef cppclass AutomatonCPP "Automaton":
        AutomatonCPP(int max_nodes)
        void init_logits(int vocab_size, int top_k) except +
        void set_pair_copy(bool enabled) except +
        void update_pair_rows(const vector[int]& previous, const vector[int]& tokens,
                              const vector[vector[int]]& rows,
                              const vector[vector[double]]& log_probs) except +
        void set_copy_probability_profiles(const vector[double]& root, const vector[double]& copy, double unknown) except +
        void set_copy_probability_policy(bool enabled) except +
        void set_copy_probability_eos(int token) except +
        void update(const vector[int]& tokens, const vector[vector[int]]& adj_vectors) except +
        void insert(const vector[int]& pattern, int freq) except +
        void build() except +
        void trans_tokens(const vector[int]& tokens) except +
        vector[int] copy_row(int token) except +
        DraftBufferCPP peek_lookahead(int known_root, int guessed, int max_tokens) except +
        DraftBufferCPP retrieve(int next_token, int max_num_draft, bool is_chain,
                               const vector[vector[int]]& continuations) except +
        DraftBufferCPP retrieve_suffix(const vector[int]& context, int next_token,
                                      int max_tokens, bool is_chain,
                                      const vector[vector[int]]& continuations) except +

# --- DraftBuffer Python Wrapper ---

cdef class DraftBuffer:
    cdef public list tree_candidates
    cdef public list position_ids
    cdef public list candidates
    cdef public object attn_mask
    cdef public list retrieve_indices

    def __init__(self):
        pass

    @staticmethod
    cdef DraftBuffer from_cpp(DraftBufferCPP cppbuf, bool packed=False):
        cdef DraftBuffer buf = DraftBuffer()
        cdef Py_ssize_t i, j, size = cppbuf.tree_candidates.size()
        cdef unsigned char[::1] mask
        buf.tree_candidates = cppbuf.tree_candidates
        buf.position_ids = cppbuf.position_ids
        if packed:
            # SGLang uploads a flat boolean mask; avoid thousands of Python ints.
            raw = np.empty(size * size, dtype=np.uint8)
            mask = raw
            for i in range(size):
                for j in range(size):
                    mask[i * size + j] = cppbuf.attn_mask[i][j]
            buf.attn_mask = raw.view(np.bool_)
            buf.candidates = []
        else:
            buf.candidates = [[item for item in inner] for inner in cppbuf.candidates]
            buf.attn_mask = [[item for item in inner] for inner in cppbuf.attn_mask]
        buf.retrieve_indices = [[item for item in inner] for inner in cppbuf.retrieve_indices]
        return buf

    def __repr__(self):
        return (f"<DraftBuffer tree_candidates={self.tree_candidates}, position_ids={self.position_ids}, "
                f"candidates={self.candidates}, attn_mask={self.attn_mask}, retrieve_indices={self.retrieve_indices}>")

# --- Automaton Python Interface ---

cdef class Automaton:
    cdef AutomatonCPP* _cpp

    def __cinit__(self, max_nodes=1000):
        self._cpp = new AutomatonCPP(max_nodes)

    def __dealloc__(self):
        del self._cpp

    def set_pair_copy(self, enabled=False):
        self._cpp.set_pair_copy(enabled)

    def update_pair_rows(self, previous, tokens, rows, log_probs=()):
        """Cache real successors and optional top-k conditional log probabilities."""
        self._cpp.update_pair_rows(previous, tokens, rows, log_probs)

    def init_logits(self, vocab_size, top_k):
        self._cpp.init_logits(vocab_size, top_k)

    def set_copy_probability_profiles(self, root, copy, unknown):
        self._cpp.set_copy_probability_profiles(root, copy, unknown)

    def set_copy_probability_policy(self, enabled=False):
        self._cpp.set_copy_probability_policy(enabled)

    def set_copy_probability_eos(self, token=-1):
        self._cpp.set_copy_probability_eos(token)

    def update(self, tokens, adj_vectors):
        self._cpp.update(tokens, adj_vectors)

    def insert(self, pattern, freq=1):
        self._cpp.insert(pattern, freq)

    def build(self):
        self._cpp.build()

    def trans_tokens(self, tokens):
        self._cpp.trans_tokens(tokens)

    def copy_row(self, token):
        """Return the current Copy candidates, including temporary root proposals."""
        return self._cpp.copy_row(token)

    def peek_lookahead(self, known_root, guessed, max_tokens=64):
        """Read an existing text chain under an uncommitted guessed successor."""
        cdef DraftBufferCPP cppbuf = self._cpp.peek_lookahead(known_root, guessed, max_tokens)
        return DraftBuffer.from_cpp(cppbuf)

    def peek_tokens(self, known_root, guessed, max_tokens=64):
        """Read the same lookahead chain without converting its unused mask."""
        cdef DraftBufferCPP cppbuf = self._cpp.peek_lookahead(known_root, guessed, max_tokens)
        return cppbuf.tree_candidates

    def retrieve(self, next_token, max_num_draft=64, is_chain=False, continuations=(), context=None,
                 packed=False):
        """Build from committed text suffixes; None uses native lazy matching.

        context excludes next_token. Only its last nine tokens are needed
        because the private text index stores patterns of at most ten tokens.
        """
        cdef DraftBufferCPP cppbuf
        if context is None:
            cppbuf = self._cpp.retrieve(
                <int>next_token, max_num_draft, is_chain, continuations)
        else:
            cppbuf = self._cpp.retrieve_suffix(
                context[-9:], <int>next_token, max_num_draft, is_chain, continuations)
        return DraftBuffer.from_cpp(cppbuf, packed)
