#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__) && !defined(__CUDACC__)
#include <immintrin.h>
#define FORETREE_AXIS_AVX512 1
#endif

#include "foretree/tree/packed_tree.hpp"
#include "foretree/split/split_helpers.hpp"

namespace foretree {

// Numeric inference cache. Siblings are adjacent, so one child index suffices.
// The original PackedTree remains the source for exports and explanations.
class BinnedAxisPredictor {
    struct Split {
        uint16_t feature;
        uint16_t threshold;
        uint16_t missing_left;
        uint16_t left; // zero marks a leaf
    };
    static_assert(sizeof(Split) == 8);
    std::vector<Split> splits_;
    std::vector<double> leaves_;
    unsigned depth_ = 0;
    bool complete_ = false;

    template <class Code>
    static unsigned child_(const Split& split, const Code* row) {
        const unsigned code = row[split.feature];
        return split.left + (code > split.threshold && code != split.missing_left);
    }

#ifdef FORETREE_AXIS_AVX512
    // Each lane traverses one row. Gather the containing 32-bit word
    // within this 16-row block, then extract the requested byte or halfword.
    template <class Code>
#if !defined(__clang__)
    __attribute__((optimize("fp-contract=off")))
#endif
    __attribute__((target("avx512f")))
    int add_vectors_(const Code* input, int features, int rows, double weight,
                     double* output, int outputs) const {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
        const auto stride = _mm512_mullo_epi32(_mm512_set1_epi32(features),
            _mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
        const auto low = _mm512_set1_epi32(65535);
        const auto code_mask = _mm512_set1_epi32(sizeof(Code) == 1 ? 255 : 65535);
        const auto zero = _mm512_setzero_si512();
        const auto* base = reinterpret_cast<const unsigned char*>(splits_.data());
        int r = 0;
        for (; rows - r >= 16; r += 16) {
            auto ids = _mm512_set1_epi32(complete_ ? 1 : 0);
            for (unsigned level = 0; level < depth_; ++level) {
                const auto links = _mm512_mask_i32gather_epi32(zero, 0xffff, ids, base + 4, 8);
                const auto left = _mm512_maskz_srli_epi32(0xffff, links, 16);
                const auto active = _mm512_cmpneq_epi32_mask(left, zero);
                if (!active) break;
                const auto tests = _mm512_mask_i32gather_epi32(zero, active, ids, base, 8);
                const auto offsets = _mm512_add_epi32(stride, _mm512_and_si512(tests, low));
                constexpr int shift = sizeof(Code) == 1 ? 2 : 1;
                const auto words = _mm512_mask_i32gather_epi32(zero, active,
                    _mm512_maskz_srli_epi32(0xffff, offsets, shift),
                    input + static_cast<size_t>(r) * features, 4);
                const auto bits = _mm512_maskz_slli_epi32(0xffff,
                    _mm512_and_si512(offsets, _mm512_set1_epi32((1 << shift) - 1)), 5 - shift);
                const auto codes = _mm512_and_si512(_mm512_maskz_srlv_epi32(0xffff, words, bits), code_mask);
                const auto right = _mm512_cmpgt_epi32_mask(codes, _mm512_maskz_srli_epi32(0xffff, tests, 16)) &
                                   _mm512_cmpneq_epi32_mask(codes, _mm512_and_si512(links, low));
                ids = _mm512_mask_mov_epi32(ids, active,
                    _mm512_mask_add_epi32(left, right, left, _mm512_set1_epi32(1)));
            }
            alignas(64) unsigned indices[16];
            if (complete_)
                ids = _mm512_sub_epi32(ids, _mm512_set1_epi32(static_cast<int>(leaves_.size())));
            _mm512_store_si512(indices, ids);
            for (int i = 0; i < 16; ++i)
                output[static_cast<size_t>(r + i) * outputs] += weight * leaves_[indices[i]];
        }
        return r;
    }
#endif

public:
    void build(const PackedTree& tree, std::span<const int> missing) {
        splits_.clear();
        leaves_.clear();
        complete_ = false;
        depth_ = 0;
        if (tree.empty() || tree.outputs != 1 || tree.node_count() > UINT16_MAX ||
            static_cast<size_t>(tree.root) >= tree.node_count())
            return;

        std::vector<int> order{tree.root};
        order.reserve(tree.node_count());
        splits_.reserve(tree.node_count());
        size_t next_level = 1;
        for (size_t i = 0; i < order.size(); ++i) {
            if (i == next_level) {
                ++depth_;
                next_level = order.size();
            }
            const int id = order[i];
            if (tree.leaf_flags[id]) {
                splits_.push_back({});
                continue;
            }
            const int f = tree.features[id];
            if (tree.split_kinds[id] != static_cast<uint8_t>(splitx::SplitKind::Axis) ||
                std::isfinite(tree.split_values[id]) || f < 0 || f > UINT16_MAX ||
                static_cast<size_t>(f) >= missing.size() || missing[f] > UINT16_MAX ||
                static_cast<size_t>(tree.left_children[id]) >= tree.node_count() ||
                static_cast<size_t>(tree.right_children[id]) >= tree.node_count() ||
                tree.thresholds[id] < 0 || tree.thresholds[id] >= missing[f] ||
                order.size() + 2 > tree.node_count()) {
                splits_.clear();
                return;
            }
            // When missing goes right, comparing against the threshold itself
            // makes the missing exception a no-op, including for code 65535.
            splits_.push_back({static_cast<uint16_t>(f), static_cast<uint16_t>(tree.thresholds[id]),
                static_cast<uint16_t>(tree.missing_left[id] ? missing[f] : tree.thresholds[id]),
                static_cast<uint16_t>(order.size())});
            order.push_back(tree.left_children[id]);
            order.push_back(tree.right_children[id]);
        }
        // Small trees use a complete heap to avoid per-row termination checks
        // on portable CPUs. Limit padding for asymmetric trees.
        complete_ = depth_ <= 8 && (1u << depth_) <= 2 * order.size();
        if (complete_) {
            const unsigned width = 1u << depth_;
            std::vector<Split> heap(width);
            std::vector<unsigned> ids(2 * width);
            for (unsigned i = 1; i < width; ++i) {
                const auto split = splits_[ids[i]];
                heap[i] = split.left ? split : Split{0, UINT16_MAX, 0, 0};
                heap[i].left = static_cast<uint16_t>(2 * i);
                ids[2 * i] = split.left ? split.left : ids[i];
                ids[2 * i + 1] = split.left ? split.left + 1 : ids[i];
            }
            splits_.swap(heap);
            for (unsigned i = width; i < 2 * width; ++i)
                leaves_.push_back(tree.leaf_values[order[ids[i]]]);
        } else {
            leaves_.reserve(order.size());
            for (int id : order) leaves_.push_back(tree.leaf_values[id]);
        }
    }

    bool available() const { return !leaves_.empty(); }

    template <class Code>
    double predict(const Code* row) const {
        if (complete_) {
            unsigned id = 1;
            while (id < leaves_.size()) id = child_(splits_[id], row);
            return leaves_[id - leaves_.size()];
        }
        unsigned id = 0;
        while (splits_[id].left)
            id = child_(splits_[id], row);
        return leaves_[id];
    }

    template <class Code>
    void add(const Code* input, int features, int rows, double weight, double* output, int outputs) const {
        int r = 0;
#ifdef FORETREE_AXIS_AVX512
        if (rows >= (complete_ ? 128 : 16) && features <= INT32_MAX / 16 &&
            __builtin_cpu_supports("avx512f"))
            r = add_vectors_(input, features, rows, weight, output, outputs);
#endif
        if (complete_) {
            constexpr int lanes = 8;
            for (; rows - r >= lanes; r += lanes) {
                std::array<unsigned, lanes> ids;
                ids.fill(1);
                for (unsigned level = 0; level < depth_; ++level)
                    for (int i = 0; i < lanes; ++i)
                        ids[i] = child_(splits_[ids[i]], input + static_cast<size_t>(r + i) * features);
                for (int i = 0; i < lanes; ++i)
                    output[static_cast<size_t>(r + i) * outputs] += weight * leaves_[ids[i] - leaves_.size()];
            }
        }
        for (; r < rows; ++r)
            output[static_cast<size_t>(r) * outputs] += weight * predict(input + static_cast<size_t>(r) * features);
    }
};

} // namespace foretree
#ifdef FORETREE_AXIS_AVX512
#undef FORETREE_AXIS_AVX512
#endif
