#pragma once

#include <algorithm>

namespace d128_panel {

constexpr int QueryBlock = 64;
constexpr int KeyBlock = 128;
constexpr int ProducerWindow = 2048 / QueryBlock;
constexpr int ConsumerWindow = 512 / KeyBlock;

struct Bounds {
    int query_begin, query_count, key_begin, key_count;

    constexpr int query_end() const { return query_begin + query_count; }
    constexpr int key_end() const { return key_begin + key_count; }
};

template <class Launch>
void each(int query_tiles, int key_tiles, int query_panel, int key_panel, bool causal, Launch&& launch) {
    for (int key = 0; key < key_tiles; key += key_panel) {
        int const keys = std::min(key_panel, key_tiles - key);
        int const first_query = causal ? (2 * key / query_panel) * query_panel : 0;
        for (int query = first_query; query < query_tiles; query += query_panel) {
            int const rows = std::min(query_panel, query_tiles - query);
            launch(Bounds{query, rows, key, keys});
        }
    }
}

}  // namespace d128_panel
