"""Initialize successor rows and their calibrated expansion scores."""

import json
from functools import lru_cache


@lru_cache(maxsize=3)
def load_prior_rows(path):
    rows = json.loads(path.read_text())["rows"]
    return {int(token): (row[:2] + [0] * 8)[:8] for token, row in rows.items()}


class CopyPrior:
    def __init__(self, vocab, assets):
        self.vocab = vocab
        self.prior_rows = load_prior_rows(assets["prior"])
        self.rank_profile = assets["profile"]

    def seed(self, automaton, eos_token):
        automaton.init_logits(self.vocab, 8)
        automaton.set_copy_probability_profiles(**self.rank_profile)
        automaton.set_copy_probability_eos(eos_token)
        automaton.set_copy_probability_policy(True)
        automaton.update(list(self.prior_rows), list(self.prior_rows.values()))
