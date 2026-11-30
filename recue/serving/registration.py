"""Register ReCue on SGLang's irregular-tree verification path."""

from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_registry import CustomSpecAlgo


class ReCueSpecAlgo(CustomSpecAlgo):
    def is_ngram(self):
        return True

    def has_draft_kv(self):
        return False

    def carries_draft_hidden_states(self):
        return False

    def need_topk(self):
        return False

    def create_future_map(
        self, device, req_to_token_pool, needs_cpu_seq_lens=True, needs_confidence_relay=False
    ):
        from sglang.srt.managers.overlap_utils import FutureMap

        return FutureMap(
            device, self, req_to_token_pool, needs_cpu_seq_lens, needs_confidence_relay
        )

    def handle_server_args(self, server_args):
        from sglang.srt.arg_groups.speculative_hook import _handle_ngram
        from sglang.srt.model_executor.cuda_graph_config import Backend

        if server_args.speculative_num_draft_tokens is None:
            server_args.speculative_num_draft_tokens = 64
        if server_args.speculative_num_draft_tokens not in (8, 64):
            raise ValueError("ReCue uses 64 verification nodes, or 8 for concurrent serving")
        if server_args.speculative_ngram_external_corpus_path is not None:
            raise ValueError("ReCue uses the bundled prediction bank")
        _handle_ngram(server_args)
        if server_args.tp_size != 1 or server_args.pp_size != 1:
            raise ValueError("ReCue requires TP=1 and PP=1")
        if not server_args.disable_radix_cache or server_args.chunked_prefill_size != -1:
            raise ValueError("Set --disable-radix-cache --chunked-prefill-size -1")
        graph = server_args.cuda_graph_config
        if graph.prefill.backend != Backend.DISABLED:
            raise ValueError("Disable prefill CUDA graphs for ReCue")
        if graph.decode.backend not in (Backend.DISABLED, Backend.FULL):
            raise ValueError("Use full or disabled decode CUDA graphs")
        if graph.decode.backend == Backend.FULL:
            server_args.enable_return_hidden_states = True
            server_args.return_hidden_states_mode = "full"


@SpeculativeAlgorithm.register("RECUE", supports_overlap=False, spec_class=ReCueSpecAlgo)
def worker_factory(server_args):
    from .worker import ReCueWorker

    return ReCueWorker
