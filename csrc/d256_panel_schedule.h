#pragma once

#include <algorithm>

namespace d256_panel {

constexpr int BlockRows = 64;
constexpr int PromotionTiles = 8;

constexpr bool packed_cp_p1(int query_rows, int key_rows, bool causal, int heads) {
    return heads == 2 && query_rows == 262144 && key_rows == (causal ? 262144 : 131072);
}

struct Bounds {
    int query_begin;
    int query_count;
    int key_begin;
    int key_count;

    constexpr int query_end() const { return query_begin + query_count; }
    constexpr int key_end() const { return key_begin + key_count; }
};

template <typename Launch>
void each(int query_tiles, int key_tiles, int query_panel, int key_panel,
          bool causal, Launch &&launch) {
    for (int key = 0; key < key_tiles; key += key_panel) {
        int const key_count = std::min(key_panel, key_tiles - key);
        int const first_query = causal ? (key / query_panel) * query_panel : 0;
        for (int query = first_query; query < query_tiles; query += query_panel) {
            int const query_count = std::min(query_panel, query_tiles - query);
            launch(Bounds{query, query_count, key, key_count});
        }
    }
}

}  // namespace d256_panel
