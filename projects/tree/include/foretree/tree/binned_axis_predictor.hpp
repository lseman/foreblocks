#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

#include "foretree/tree/packed_tree.hpp"
#include "foretree/split/split_helpers.hpp"

namespace foretree {

// Complete binary layout for shallow numeric trees. Children are computed
// from the parent index. Early leaves are repeated at the last level.
class BinnedAxisPredictor {
    struct Split {
        int feature;
        int missing_left_code;
        uint16_t threshold;
    };
    std::vector<Split> splits_; // one-based heap indices
    std::vector<double> leaves_;

    template <class Code>
    size_t child_(size_t index, const Code* row) const {
        const auto& split = splits_[index];
        const int code = row[split.feature];
        return 2 * index + (code > split.threshold && code != split.missing_left_code);
    }

public:
    void build(const PackedTree& tree, std::span<const int> missing) {
        splits_.clear();
        leaves_.clear();
        if (tree.empty() || tree.outputs != 1)
            return;

        std::vector<int> level{tree.root};
        splits_.resize(1);
        while (std::any_of(level.begin(), level.end(), [&](int id) { return !tree.leaf_flags[id]; })) {
            // Cap both working set and padding for deep or asymmetric trees.
            if (level.size() > 128 || level.size() > tree.node_count()) {
                splits_.clear();
                return;
            }
            std::vector<int> next;
            next.reserve(2 * level.size());
            for (int id : level) {
                if (tree.leaf_flags[id]) {
                    splits_.push_back({0, -1, UINT16_MAX});
                    next.push_back(id);
                    next.push_back(id);
                    continue;
                }
                const int f = tree.features[id];
                if (tree.split_kinds[id] != static_cast<uint8_t>(splitx::SplitKind::Axis) ||
                    std::isfinite(tree.split_values[id]) || f < 0 || static_cast<size_t>(f) >= missing.size() ||
                    static_cast<size_t>(tree.left_children[id]) >= tree.node_count() ||
                    static_cast<size_t>(tree.right_children[id]) >= tree.node_count() ||
                    tree.thresholds[id] < 0 || tree.thresholds[id] >= missing[f]) {
                    splits_.clear();
                    return;
                }
                splits_.push_back({f, tree.missing_left[id] ? missing[f] : -1, static_cast<uint16_t>(tree.thresholds[id])});
                next.push_back(tree.left_children[id]);
                next.push_back(tree.right_children[id]);
            }
            level.swap(next);
        }
        leaves_.reserve(level.size());
        for (int id : level)
            leaves_.push_back(tree.leaf_values[id]);
    }

    bool available() const { return !leaves_.empty(); }

    template <class Code>
    double predict(const Code* row) const {
        size_t id = 1;
        while (id < leaves_.size())
            id = child_(id, row);
        return leaves_[id - leaves_.size()];
    }

    template <class Code>
    void add(const Code* input, int features, int rows, double weight, double* output, int outputs) const {
        constexpr int lanes = 8;
        int r = 0;
        for (; rows - r >= lanes; r += lanes) {
            std::array<size_t, lanes> ids;
            ids.fill(1);
            for (size_t width = 1; width < leaves_.size(); width *= 2)
                for (int i = 0; i < lanes; ++i)
                    ids[i] = child_(ids[i], input + static_cast<size_t>(r + i) * features);
            for (int i = 0; i < lanes; ++i)
                output[static_cast<size_t>(r + i) * outputs] += weight * leaves_[ids[i] - leaves_.size()];
        }
        for (; r < rows; ++r)
            output[static_cast<size_t>(r) * outputs] += weight * predict(input + static_cast<size_t>(r) * features);
    }
};

} // namespace foretree
