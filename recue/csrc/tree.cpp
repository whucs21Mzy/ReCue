#include <cstdint>
#include <deque>
#include <map>
#include <cmath>
#include <unordered_set>
#include <set>
#include <unordered_map>
#include <vector>
#include <queue>
#include <algorithm>
#include <list>
#include <cassert>
#include <stdexcept>
#include <memory>
#include <utility>

struct TrieNode {
    std::unordered_map<int, TrieNode*> children;
    TrieNode* fail = nullptr;
    TrieNode* parent = nullptr;
    int token = -1;
    int freq = 0;
    int depth = 0;

    void clear() {
        parent = nullptr;
        fail = nullptr;
        children.clear();
        token = -1;
        freq = 0;
        depth = 0;
    }
};

struct DraftBuffer {
    std::vector<int> tree_candidates;
    std::vector<int> position_ids;

    std::vector<std::vector<int>> candidates;
    std::vector<std::vector<int>> attn_mask;
    std::vector<std::vector<int>> retrieve_indices;
};

class Trie;

// Logits Tree construction.
class TokenBin {
private:
    // Fixed-width rows are contiguous to avoid one heap allocation per token.
    std::vector<int> adj_matrix;
    std::vector<unsigned char> observed;
    int top_k;
    bool probability_policy = false;
    int probability_eos = -1;
    std::vector<double> root_logp, copy_logp;
    double copy_log_mass = 0.;
    double unknown_logp = -20.;
    bool pair_copy_enabled = false;
    size_t pair_capacity = 10000;
    struct PairRow {
        std::vector<int> tokens;
        std::vector<double> log_probs;  // Empty until a real verification supplies them.
    };
    std::unordered_map<uint64_t, PairRow> pair_rows;
    std::deque<uint64_t> pair_order;
    static uint64_t pair_key(int previous, int token) {
        return (uint64_t(uint32_t(previous)) << 32) | uint32_t(token);
    }

public:
    void set_pair_copy(bool enabled) { pair_copy_enabled = enabled; }
    void update_pair_rows(const std::vector<int>& previous, const std::vector<int>& tokens,
                          const std::vector<std::vector<int>>& rows,
                          const std::vector<std::vector<double>>& log_probs) {
        if (previous.size() != tokens.size() || rows.size() != tokens.size() ||
            (!log_probs.empty() && log_probs.size() != tokens.size()))
            throw std::invalid_argument("Pair row dimensions differ");
        for (size_t i = 0; i < tokens.size(); ++i) {
            if (previous[i] < 0 || tokens[i] < 0 ||
                size_t(previous[i]) >= observed.size() || size_t(tokens[i]) >= observed.size() ||
                rows[i].size() != size_t(top_k))
                throw std::invalid_argument("Invalid pair Copy row");
            if (!log_probs.empty()) {
                if (log_probs[i].size() != size_t(top_k))
                    throw std::invalid_argument("Pair probability width differs");
                double mass = 0.;
                for (double value : log_probs[i]) {
                    if (!std::isfinite(value) || value > 0.)
                        throw std::invalid_argument("Invalid pair log probability");
                    mass += std::exp(value);
                }
                if (std::abs(mass - 1.) > 1e-8)
                    throw std::invalid_argument("Pair probabilities must sum to one");
            }
            const uint64_t key = pair_key(previous[i], tokens[i]);
            if (!pair_rows.count(key)) {
                if (pair_rows.size() >= pair_capacity) {
                    pair_rows.erase(pair_order.front());
                    pair_order.pop_front();
                }
                pair_order.push_back(key);
            }
            // IDs and probabilities share the same last writer and FIFO lifetime.
            pair_rows[key] = {rows[i], log_probs.empty() ? std::vector<double>{} : log_probs[i]};
        }
    }
    void set_copy_probability_profiles(const std::vector<double>& root,
                                       const std::vector<double>& copy, double unknown) {
        if (root.size() != static_cast<size_t>(top_k) || copy.size() != root.size()
            || unknown <= 0. || unknown >= 1.)
            throw std::invalid_argument("Invalid Copy probability profile");
        root_logp.clear();
        copy_logp.clear();
        for (size_t i = 0; i < root.size(); ++i) {
            if (root[i] <= 0. || root[i] >= 1.)
                throw std::invalid_argument("Invalid rank probability");
            root_logp.push_back(std::log(root[i]));
        }
        for (double value : copy) {
            if (value <= 0. || value >= 1.)
                throw std::invalid_argument("Invalid rank probability");
            copy_logp.push_back(std::log(value));
        }
        double mass = 0.;
        for (double value : copy_logp) mass += std::exp(value);
        copy_log_mass = std::log(mass);
        unknown_logp = std::log(unknown);
    }
    void set_copy_probability_policy(bool enabled) {
        if (enabled && root_logp.size() != static_cast<size_t>(top_k))
            throw std::invalid_argument("Set probabilities before enabling");
        probability_policy = enabled;
    }
    void set_copy_probability_eos(int token) { probability_eos = token; }

    std::vector<int> copy_row(int token) const {
        if (token < 0 || static_cast<size_t>(token) >= observed.size()) return {};
        auto first = adj_matrix.begin() + static_cast<size_t>(token) * top_k;
        return std::vector<int>(first, first + top_k);
    }

    TokenBin(int vocab_size, int top_k) : top_k(top_k) {
        adj_matrix.resize(static_cast<size_t>(vocab_size) * top_k);
        observed.resize(vocab_size, 0);
        // Rows not observed yet intentionally remain zero-filled and act as
        // padding/fallback entries until cached logits are available.
    }

    void update(const std::vector<int>& input_ids, const std::vector<std::vector<int>>& adj_vectors) {
        for (size_t i = 0; i < input_ids.size(); ++i) {
            int token_id = input_ids[i];

            if (token_id < 0 || static_cast<size_t>(token_id) >= observed.size()) {
                continue;
            }
            if (adj_vectors[i].size() != static_cast<size_t>(top_k))
                throw std::invalid_argument("Invalid Copy row width");
            std::copy(adj_vectors[i].begin(), adj_vectors[i].end(),
                      adj_matrix.begin() + static_cast<size_t>(token_id) * top_k);
            observed[token_id] = std::any_of(adj_vectors[i].begin(), adj_vectors[i].end(),
                                           [](int token) { return token >= 0; });
        }
    }

    // Expand the Logits Tree directly into the merged candidate trie.
    // Breadth follows the logical Logits Tree; capacity follows unique
    // merged nodes (excluding the sentinel root).
    void refill(
        Trie& candidate_trie,
        TrieNode* start_node,
        int start_token,
        int max_num_draft,
        bool is_chain = false
    );
};

class Trie {
protected:
    TrieNode* root = nullptr;
    std::vector<TrieNode> nodes;
    std::list<TrieNode*> lru_list;
    std::unordered_map<TrieNode*, std::list<TrieNode*>::iterator> lru_map;
    TrieNode* _cur_state;
    int _node_count;
    void touch(TrieNode* node) {
        auto it = lru_map.find(node);
        assert(it != lru_map.end());
        lru_list.splice(lru_list.begin(), lru_list, it->second);
        lru_map[node] = lru_list.begin();
    }
    // Failure links are reset to root and remain lazy until the next rebuild.
    void touch_prefix(TrieNode* node) {
        while (node) {
            if (root == nullptr) {
                node->fail = node; // Root's fail points to itself
            } else {
                node->fail = root; // All other nodes' fail points to root initially
            }
            auto it = lru_map.find(node);
            assert(it != lru_map.end());
            lru_list.splice(lru_list.begin(), lru_list, it->second);
            lru_map[node] = lru_list.begin();
            node = node->parent;
        }
    }
    TrieNode* get_new_node() {
        // prefix touching preserves the leaf-only LRU eviction invariant.
        assert(lru_list.back()->children.empty());
        TrieNode* node = lru_list.back();
        if (node->parent) {
            auto it = node->parent->children.find(node->token);
            if (it != node->parent->children.end() && it->second == node) {
                node->parent->children.erase(it); // Remove this node from parent's children
            }
        }
        node->clear();
        if (root == nullptr) {
            node->fail = node; // Root's fail points to itself
        } else {
            node->fail = root; // All other nodes' fail points to root initially
        }
        touch(node);
        _node_count++;
        return node;
    }

public:
    Trie(int max_nodes)
        : nodes(std::max(max_nodes, 1)) {
        _node_count = 0;
        for (auto& node : nodes) {
            node.clear();
            lru_list.push_back(&node);
            lru_map[&node] = prev(lru_list.end());
        }
        root = get_new_node();
        _cur_state = root;
    }

    int node_count() const {
        return std::min(_node_count, static_cast<int>(nodes.size()));
    }

    // Unique draft tokens in this trie, excluding the sentinel root.
    int draft_size() const {
        return node_count() - 1;
    }

    TrieNode* root_node() const {
        return root;
    }

    // Look up or insert a child without LRU eviction.
    // If the child already exists, it is reused and does not consume budget.
    // If the unique draft capacity is full, new children are not created.
    TrieNode* get_or_add_child_no_evict(
        TrieNode* parent,
        int token,
        int max_num_draft
    ) {
        assert(parent != nullptr);
        auto it = parent->children.find(token);
        if (it != parent->children.end()) {
            return it->second;
        }
        if (draft_size() >= max_num_draft) {
            return nullptr;
        }
        assert(node_count() < static_cast<int>(nodes.size()));
        TrieNode* new_node = get_new_node();
        new_node->parent = parent;
        new_node->token = token;
        new_node->depth = parent->depth + 1;
        parent->children[token] = new_node;
        return new_node;
    }

    // Walk an existing path, creating missing nodes until capacity is reached.
    TrieNode* ensure_path_no_evict(const std::vector<int>& path, int max_num_draft) {
        TrieNode* u = root;
        for (int token : path) {
            auto child = get_or_add_child_no_evict(u, token, max_num_draft);
            if (child == nullptr) {
                break;
            }
            u = child;
        }
        return u;
    }
    void insert(const std::vector<int>& pattern, int freq = 1) {
        TrieNode* u = root;
        u->freq += freq;
        for (int token : pattern) {
            touch(u); // Touch the current node
            if (!u->children.count(token)) {
                TrieNode* new_node = get_new_node();
                new_node->parent = u;
                new_node->token = token;
                new_node->depth = u->depth + 1;
                u->children[token] = new_node;
            }
            u = u->children[token];
            u->freq += freq;
        }
        touch(u); // Touch the leaf node
    }

    void reset(TrieNode* new_state = nullptr) {
        if (new_state == nullptr) {
            new_state = root; // Reset to root if no state is provided
        }
        if (!lru_map.count(new_state) || (new_state != root && new_state->token == -1)) {
            throw std::runtime_error("Not a valid state");
        }
        _cur_state = new_state;
        touch(_cur_state);
    }

    DraftBuffer flatten() {
        // Tree Attention, Sec. 2, Eq. (2).
        DraftBuffer buf;

        int trie_size = node_count() - 1; // Without root

        buf.attn_mask.resize(trie_size);

        for (int i = 0; i < trie_size; i++) {
            buf.attn_mask[i].resize(trie_size);
        }

        std::queue<TrieNode*> q; // Queue for BFS

        std::map<TrieNode*, int> seq_pos;

        int visited = 0;

        for (const auto& [_, child] : root->children) {
            q.push(child);
        }

        while (!q.empty()) {
            auto u = q.front();

            q.pop();

            seq_pos[u] = visited++; // Assign position in BFS sequence

            auto parent = u->parent;

            auto pos_u = visited - 1, pos_parent = seq_pos[parent];

            // Tree Attention, Sec. 2, Eq. (2):
            // draft position IDs are determined by tree depth.
            buf.position_ids.push_back(u->depth - 1);
            buf.tree_candidates.push_back(u->token);

            if (parent != root) {
                std::copy(buf.attn_mask[pos_parent].begin(), buf.attn_mask[pos_parent].end(), buf.attn_mask[pos_u].begin());
            }

            // Tree Attention, Sec. 2, Eq. (2):
            // each draft node attends only to itself and its ancestors.
            buf.attn_mask[pos_u][pos_u] = 1;

            for (const auto& [_, child] : u->children) {
                q.emplace(child);
            }

            if (u->children.empty()) { // Leaf node
                std::vector<int> candidate;
                std::vector<int> indices;

                while (u != root) {
                    candidate.push_back(u->token);
                    indices.push_back(seq_pos[u]);
                    u = u->parent;
                }

                // leaf to root -> root to leaf
                buf.candidates.emplace_back(candidate.rbegin(), candidate.rend());
                buf.retrieve_indices.emplace_back(indices.rbegin(), indices.rend());
            }
        }

        return buf;
    }
};

// Expand cached successors within the remaining tree budget.
inline void TokenBin::refill(
    Trie& candidate_trie,
    TrieNode* start_node,
    int start_token,
    int max_num_draft,
    bool is_chain
) {
    if (start_node == nullptr || max_num_draft <= 0) {
        return;
    }

    // N-gram paths are already in candidate_trie. Rank Copy continuations
    // by accumulated log probability and use only the remaining node budget.
    if (probability_policy && !is_chain && start_token != probability_eos) {
        struct Edge {
            double score;
            unsigned long long order;
            TrieNode* parent;
            int token;
            int depth;
        };
        struct Compare {
            bool operator()(const Edge& a, const Edge& b) const {
                return a.score == b.score ? a.order > b.order : a.score < b.score;
            }
        };
        std::priority_queue<Edge, std::vector<Edge>, Compare> pending;
        std::unordered_set<TrieNode*> expanded;
        unsigned long long order = 0;
        auto schedule = [&](TrieNode* node, int token, double score, int depth) {
            if (token < 0 || static_cast<size_t>(token) >= observed.size())
                return;
            if (depth > 0 && token == probability_eos)
                return;
            const int* row = adj_matrix.data() + static_cast<size_t>(token) * top_k;
            const std::vector<double>* row_log_probs = nullptr;
            if (pair_copy_enabled && depth > 0 && node->parent != nullptr) {
                auto found = pair_rows.find(pair_key(node->parent->token, token));
                if (found != pair_rows.end()) {
                    row = found->second.tokens.data();
                    // Root proposals retain their calibrated scores, including cycles.
                    if (token != start_token && !found->second.log_probs.empty())
                        row_log_probs = &found->second.log_probs;
                }
            }
            for (int i = 0; i < top_k; ++i) {
                const int word = row[i];
                if (word < 0)
                    continue;
                const double edge = depth == 0
                    ? root_logp[i]
                    : (row_log_probs ? (*row_log_probs)[i] + copy_log_mass
                                     : (observed[token] ? copy_logp[i] : unknown_logp));
                pending.push({score + edge, order++, node, word, depth + 1});
            }
        };
        expanded.insert(start_node);
        schedule(start_node, start_token, 0., 0);
        while (!pending.empty() && candidate_trie.draft_size() < max_num_draft) {
            const Edge edge = pending.top();
            pending.pop();
            auto child = candidate_trie.get_or_add_child_no_evict(
                edge.parent, edge.token, max_num_draft);
            if (child == nullptr)
                continue;
            if (expanded.insert(child).second)
                schedule(child, edge.token, edge.score, edge.depth);
        }
        if (candidate_trie.draft_size() < max_num_draft) {
            probability_policy = false;
            refill(candidate_trie, start_node, start_token, max_num_draft, is_chain);
            probability_policy = true;
        }
        return;
    }

    struct RefillState {
        TrieNode* trie_node;
        int token;
        int breadth;
        int depth;
    };

    std::vector<RefillState> q;
    std::unordered_map<TrieNode*, int> scheduled_breadth;

    const int init_breadth = is_chain ? 1 : top_k;
    q.push_back({start_node, start_token, init_breadth, 0});
    scheduled_breadth[start_node] = init_breadth;

    size_t head = 0;
    while (head < q.size()) {
        const RefillState u = q[head++];

        if (u.breadth <= 0 || u.token < 0 || static_cast<size_t>(u.token) >= observed.size()) {
            continue;
        }
        // the root starts from the full breadth; deeper nodes start
        // from half of their parent's breadth.
        int next_breadth = u.depth == 0 ? u.breadth : (u.breadth >> 1);
        const int next_depth = u.depth + 1;

        for (int i = 0; i < u.breadth; ++i) {
            const int child_token = adj_matrix[static_cast<size_t>(u.token) * top_k + i];
            // Eq. (3): later siblings receive progressively smaller breadth.
            // Rank still determines breadth even when the child already exists.
            const int child_breadth = std::max(1, next_breadth);
            next_breadth >>= 1;

            TrieNode* child = candidate_trie.get_or_add_child_no_evict(
                u.trie_node, child_token, max_num_draft);

            if (child == nullptr) {
                continue;
            }

            auto sit = scheduled_breadth.find(child);
            if (sit != scheduled_breadth.end()) {
                // First visit keeps the (largest) rank-0 breadth.
                assert(child_breadth <= sit->second);
                continue;
            }
            scheduled_breadth.emplace(child, child_breadth);
            q.push_back({child, child_token, child_breadth, next_depth});
        }
    }
}

class Automaton : public Trie {
private:
    int min_depth;
    std::unique_ptr<TokenBin> token_bin = nullptr;

    // Read matching suffixes directly; lazy failure links can omit them.
    // This lookup does not update the cursor, LRU, frequencies or Copy rows.
    std::vector<TrieNode*> suffix_borders(const std::vector<int>& context,
                                         int next_token, bool is_chain) const {
        std::vector<TrieNode*> result;
        for (size_t start = 0; start <= context.size(); ++start) {
            TrieNode* node = root;
            bool found = true;
            for (size_t i = start; i < context.size(); ++i) {
                auto it = node->children.find(context[i]);
                if (it == node->children.end()) { found = false; break; }
                node = it->second;
            }
            if (!found) continue;
            auto it = node->children.find(next_token);
            if (it != node->children.end() && it->second->depth >= min_depth) {
                result.push_back(it->second);
                if (is_chain) break;
            }
        }
        return result;
    }

public:
    Automaton(int max_nodes, int min_depth = 2)
        : Trie(max_nodes),
          min_depth(std::max(min_depth, 1)) {}

    void init_logits(int vocab_size, int top_k) {
        token_bin = std::make_unique<TokenBin>(vocab_size, top_k);
    }

    void set_copy_probability_profiles(const std::vector<double>& root,
                                       const std::vector<double>& copy,double unknown) {
        if(!token_bin) throw std::invalid_argument("Initialize logits first");
        token_bin->set_copy_probability_profiles(root,copy,unknown);
    }
    void set_copy_probability_policy(bool enabled) {
        if(!token_bin) throw std::invalid_argument("Initialize logits first");
        token_bin->set_copy_probability_policy(enabled);
    }
    void set_copy_probability_eos(int token) {
        if(!token_bin) throw std::invalid_argument("Initialize logits first");
        token_bin->set_copy_probability_eos(token);
    }

    void set_pair_copy(bool enabled) {
        if (!token_bin) throw std::invalid_argument("Initialize logits first");
        token_bin->set_pair_copy(enabled);
    }
    void update_pair_rows(const std::vector<int>& previous, const std::vector<int>& tokens,
                          const std::vector<std::vector<int>>& rows,
                          const std::vector<std::vector<double>>& log_probs) {
        if (!token_bin) throw std::invalid_argument("Initialize logits first");
        token_bin->update_pair_rows(previous, tokens, rows, log_probs);
    }

    void update(const std::vector<int>& input_ids, const std::vector<std::vector<int>>& adj_vectors) {
        if (token_bin) {
            token_bin->update(input_ids, adj_vectors);
        }
    }

    std::vector<int> copy_row(int token) const {
        return token_bin ? token_bin->copy_row(token) : std::vector<int>{};
    }

    // Query the hypothetical suffix (..., known_root, guessed) without
    // committing either token or touching the private text index.
    DraftBuffer peek_lookahead(int known_root, int guessed, int max_tokens) {
        TrieNode* saved_state = _cur_state;
        auto saved_bin = std::move(token_bin);
        try {
            TrieNode* state = saved_state;
            _cur_state = root;
            while (state != root && !state->children.count(known_root)) state = state->fail;
            auto found = state->children.find(known_root);
            if (found != state->children.end()) _cur_state = found->second;
            DraftBuffer result = retrieve(guessed, max_tokens, true, {}, false);
            _cur_state = saved_state;
            token_bin = std::move(saved_bin);
            return result;
        } catch (...) {
            _cur_state = saved_state;
            token_bin = std::move(saved_bin);
            throw;
        }
    }

    // Keep native state maintenance, but match the committed text directly.
    DraftBuffer retrieve_suffix(const std::vector<int>& context, int next_token,
                                int max_tokens, bool is_chain,
                                const std::vector<std::vector<int>>& continuations) {
        return retrieve(next_token, max_tokens, is_chain, continuations, true, &context);
    }

    // Build Aho-Corasick failure links.
    //
    // subsequently updated lazily as described in Sec. 3.2.
    void build() {
        std::queue<TrieNode*> q;
        for (const auto& [_, child] : root->children) {
            child->fail = root;
            q.push(child);
        }
        while (!q.empty()) {
            TrieNode* cur = q.front();
            q.pop();
            for (const auto& [token, child] : cur->children) {
                TrieNode* f = cur->fail;
                while (f != root && !f->children.count(token)) {
                    f = f->fail;
                }
                if (f->children.count(token)) {
                    child->fail = f->children[token];
                } else {
                    child->fail = root;
                }
                q.push(child);
            }
        }
    }
    void trans_tokens(const std::vector<int>& tokens) {
        auto& u = _cur_state;
        for (const auto& token : tokens) {
            touch(u); // Touch the current node
            if (!u->children.count(token)) { // Might switch to another sub-Trie
                while (u != root && !u->children.count(token)) {
                    u = u->fail; // Keep going up the trie until we find a match or reach the root
                }
                // TouchPrefix is applied after a failure-link fallback so that
                // the matched prefix path is marked recent and its fail links
                // remain lazy until the next rebuild.
                touch_prefix(u); // Update the prefix after fail transition
            }
            if (u->children.count(token)) { // Otherwise we reach the root
                u = u->children[token];
            }
        }
        touch(u); // Touch the final state after processing all tokens
    }

    DraftBuffer retrieve(int next_token, int max_num_draft, bool is_chain = false,
                         const std::vector<std::vector<int>>& continuations = {},
                         bool advance_state = true,
                         const std::vector<int>* exact_context = nullptr) {
        if (max_num_draft <= 0) {
            throw std::invalid_argument("max_num_draft must be greater than 0");
        }

        auto u = _cur_state;

        std::vector<TrieNode*> borders;

        bool state_updated = false;

        // Step 1: Find eligible border states.
        // (default 2 in the paper).
        while (u != root) {
            if (u->children.count(next_token)) {
                auto v = u->children[next_token];
                if (v->depth >= min_depth && (borders.empty() || !is_chain)) {
                    borders.push_back(v);
                }
                if (!state_updated) {
                    if (advance_state) _cur_state = v;
                    state_updated = true;
                }
            }
            u = u->fail; // Backtrack to the fail state
        }

        if (root->children.count(next_token)) {
            auto v = root->children[next_token];
            if (v->depth >= min_depth && (borders.empty() || !is_chain)) {
                borders.push_back(v);
            }
            if (!state_updated) {
                if (advance_state) _cur_state = v;
                state_updated = true;
            }
        }

        if (advance_state) {
            for (auto node : borders) {
                touch_prefix(node); // Touch the border nodes
            }
        }

        if (exact_context != nullptr) {
            borders = suffix_borders(*exact_context, next_token, is_chain);
        }

        std::nth_element(borders.begin(), borders.begin() + std::min(max_num_draft, static_cast<int>(borders.size())), borders.end(),
            [this](TrieNode* a, TrieNode* b) { return a->freq > b->freq; }); // Sort borders based on frequency (decending order)

        // Step 2: Pool continuation states across borders and keep
        // globally frequent retrieval candidates.
        // ((-freq, depth), (u, start_u))
        std::priority_queue<std::pair<std::pair<int, int>, std::pair<TrieNode*, TrieNode*>>> top_k; // Min-heap to keep track of the top_k nodes based on frequency

        std::queue<std::pair<TrieNode*, TrieNode*>> q; // (u, start_u) (of the sub-trie)

        for (const auto& border : borders) {
            q.emplace(border, border);
        }

        std::vector<std::pair<TrieNode*, TrieNode*>> current_layer; // (u, start_u)
        int current_depth = 0;

        // First BFS to find the top-k nodes based on frequency
        while (!q.empty()) {
            auto u = q.front().first, start_u = q.front().second;

            q.pop();

            auto depth = u->depth - start_u->depth;

            if (depth > current_depth) {
                bool updated = false;
                for (const auto& [v, start_v] : current_layer) {
                    if (top_k.size() < static_cast<size_t>(max_num_draft) || v->freq > -top_k.top().first.first) {
                        updated = true;
                        top_k.emplace(std::make_pair(-v->freq, v->depth), std::make_pair(v, start_v));
                        if (top_k.size() > static_cast<size_t>(max_num_draft)) {
                            top_k.pop(); // Maintain the size of the heap
                        }
                    }
                }
                current_layer.clear();
                current_depth = depth;
                if (!updated) {
                    break; // Note that the freq is non-increasing, so if not updated, break the BFS
                }
            }

            current_layer.emplace_back(u, start_u);

            if (!is_chain) {
                for (const auto& [_, child] : u->children) {
                    q.emplace(child, start_u);
                }
            } else {
                int max_child_freq = -1;
                TrieNode* max_child = nullptr;
                for (const auto& [_, child] : u->children) {
                    if (child->freq > max_child_freq) {
                        max_child_freq = child->freq;
                        max_child = child;
                    }
                }
                if (max_child) {
                    q.emplace(max_child, start_u);
                }
            }
        }

        // Process the last layer
        for (const auto& [v, start_v] : current_layer) {
            if (top_k.size() < static_cast<size_t>(max_num_draft) || v->freq > -top_k.top().first.first) {
                top_k.emplace(std::make_pair(-v->freq, v->depth), std::make_pair(v, start_v));
                if (top_k.size() > static_cast<size_t>(max_num_draft)) {
                    top_k.pop(); // Maintain the size of the heap
                }
            }
        }

        std::set<std::pair<TrieNode*, TrieNode*>> selected; // (u, start_u)

        while (!top_k.empty()) {
            auto [_, pair] = top_k.top();
            top_k.pop();
            selected.insert(pair);
        }

        // Including an empty node for root.
        // max_num_draft counts unique draft nodes excluding the sentinel root.
        Trie candidate_trie(max_num_draft + 1);

        std::vector<int> candidate;
        candidate.push_back(next_token); // In case no border is selected

        for (auto [u, start_u] : selected) {
            bool is_candidate_leaf = true;

            for (const auto& [_, child] : u->children) {
                if (selected.count({child, start_u}) > 0) {
                    is_candidate_leaf = false;
                }
            }

            if (is_candidate_leaf) { // Leaf node
                candidate.clear();

                while (u != start_u) {
                    candidate.push_back(u->token);
                    u = u->parent;
                }

                // Current root
                candidate.push_back(u->token);
                std::reverse(candidate.begin(), candidate.end()); // Reverse to get the correct order

                candidate_trie.insert(candidate);
            }
        }

        // Merge real retrieved suffixes before spending the remaining Copy
        // budget. Shared prefixes count once; no path is kept across rounds.
        for (const auto& suffix : continuations) {
            if (suffix.empty()) continue;
            std::vector<int> path{next_token};
            path.insert(path.end(), suffix.begin(), suffix.end());
            candidate_trie.ensure_path_no_evict(path, max_num_draft);
        }

        if (token_bin) {
            // Step 3: Refill Logits Tree into the merged candidate trie.
            // Repeated prefixes do not consume unique-node budget.
            TrieNode* start_node = nullptr;
            int start_token = next_token;

            if (is_chain) {
                start_node = candidate_trie.ensure_path_no_evict(candidate, max_num_draft);
                if (start_node == nullptr || start_node == candidate_trie.root_node()) {
                    start_node = candidate_trie.get_or_add_child_no_evict(
                        candidate_trie.root_node(), candidate.back(), max_num_draft);
                }
                if (start_node != nullptr && start_node != candidate_trie.root_node()) {
                    start_token = start_node->token;
                }
            } else {
                start_node = candidate_trie.get_or_add_child_no_evict(
                    candidate_trie.root_node(), next_token, max_num_draft);
                start_token = next_token;
            }

            if (start_node != nullptr && start_node != candidate_trie.root_node()) {
                token_bin->refill(
                    candidate_trie,
                    start_node,
                    start_token,
                    max_num_draft,
                    is_chain
                );
            }
        }

        if (candidate_trie.node_count() == 1) { // Only root
            candidate_trie.insert(candidate); // Insert the fallback candidate
        }

        return candidate_trie.flatten(); // Flatten the candidate Trie to get the draft buffer
    }

};
