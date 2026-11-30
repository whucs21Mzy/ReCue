"""Use existing root candidates as lookahead keys in the private text Trie."""


def lookahead_chains(automaton, root, special_tokens, eos_token):
    """Retrieve continuations for (root, guessed) in root-rank order."""
    chains = []
    for guessed in dict.fromkeys(automaton.copy_row(root)):
        if guessed in special_tokens:
            continue
        retrieved = automaton.peek_lookahead(root, guessed).tree_candidates
        suffix = []
        for token in retrieved:
            if token in special_tokens and token != eos_token:
                break
            suffix.append(token)
            if token == eos_token:
                break
        if len(suffix) > 1:
            chains.append(suffix)
    return chains
