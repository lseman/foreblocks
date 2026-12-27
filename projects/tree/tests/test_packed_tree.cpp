#include <cassert>
#include <vector>

#include "foretree/tree/packed_tree_builder.hpp"
#include "foretree/tree/binned_axis_predictor.hpp"

template<class Code>
void check_deep_axis_batches(Code missing) {
    // Right-leaning tree with twelve splits, including early exits and
    // missing values. Odd feature count exercises unaligned gather inputs.
    std::vector<foretree::Node> nodes(25);
    for (int i = 0; i < 25; ++i) {
        auto& node = nodes[i];
        node.id = i;
        node.is_leaf = (i % 2 == 1 || i == 24);
        if (node.is_leaf) {
            node.leaf_values = {i * 0.1};
        } else {
            node.feature = 2;
            node.thr = i / 2;
            node.miss_left = i == 6;
            node.left = i + 1;
            node.right = i + 2;
        }
    }
    foretree::BinnedAxisPredictor predictor;
    const std::vector<int> codes{missing, missing, missing};
    predictor.build(foretree::PackedTreeBuilder::build(nodes, 1), codes);
    assert(predictor.available());
    for (int n : {1, 15, 16, 17, 31, 32, 65, 257}) {
        std::vector<Code> input(3 * n);
        std::vector<double> out(2 * n, 0.3);
        for (int r = 0; r < n; ++r)
            input[3 * r + 2] = r % 13 == 0 ? missing : static_cast<Code>(r % 15);
        predictor.add(input.data(), 3, n, 0.17, out.data() + 1, 2);
        for (int r = 0; r < n; ++r) {
            const int code = input[3 * r + 2];
            const int leaf = code == missing ? 7 : std::min(24, 2 * code + 1);
            const double expected = leaf * 0.1;
            assert(predictor.predict(input.data() + 3 * r) == expected);
            assert(out[2 * r] == 0.3 && out[2 * r + 1] == 0.3 + 0.17 * expected);
        }
    }
}

int main() {
    check_deep_axis_batches<uint8_t>(255);
    check_deep_axis_batches<uint16_t>(65535);
    std::vector<foretree::Node> nodes(3);
    nodes[0].id = 0;
    nodes[0].is_leaf = false;
    nodes[0].feature = 2;
    nodes[0].thr = 4;
    nodes[0].left = 1;
    nodes[0].right = 2;
    nodes[0].C = 12;
    nodes[1].id = 1;
    nodes[1].leaf_values = {-1.5};
    nodes[1].C = 5;
    nodes[2].id = 2;
    nodes[2].leaf_values = {2.25};
    nodes[2].C = 7;

    const foretree::PackedTree packed = foretree::PackedTreeBuilder::build(nodes, 1);
    assert(packed.root == 0);
    assert(packed.node_count() == 3);
    assert(packed.features[0] == 2);
    assert(packed.left_children[0] == 1);
    assert(packed.right_children[0] == 2);
    assert(packed.leaf_values[1] == -1.5);
    assert(packed.leaf_values[2] == 2.25);

    nodes[0].split_kind = foretree::splitx::SplitKind::PairInteraction;
    nodes[0].pair_feature_a = 0;
    nodes[0].pair_feature_b = 1;
    nodes[0].pair_threshold_a = 2;
    nodes[0].pair_threshold_b = 3;
    nodes[0].pair_quadrant_mask = 9;
    nodes[0].pair_missing_left = false;
    const foretree::PackedTree pair_packed = foretree::PackedTreeBuilder::build(nodes, 1);
    assert(pair_packed.split_kinds[0] == static_cast<uint8_t>(foretree::splitx::SplitKind::PairInteraction));
    assert(pair_packed.pair_features_a[0] == 0);
    assert(pair_packed.pair_features_b[0] == 1);
    assert(pair_packed.pair_thresholds_a[0] == 2);
    assert(pair_packed.pair_thresholds_b[0] == 3);
    assert(pair_packed.pair_quadrant_masks[0] == 9);
    assert(pair_packed.missing_left[0] == 0);

    // An asymmetric tree exercises padded leaves, both missing routes,
    // two output strides and the scalar tail after a full batch.
    nodes.resize(5);
    nodes[0].split_kind = foretree::splitx::SplitKind::Axis;
    nodes[0].miss_left = true;
    nodes[2].is_leaf = false;
    nodes[2].feature = 1;
    nodes[2].thr = 299;
    nodes[2].miss_left = false;
    nodes[2].left = 3;
    nodes[2].right = 4;
    nodes[3].id = 3;
    nodes[3].leaf_values = {7.};
    nodes[4].id = 4;
    nodes[4].leaf_values = {-2.};
    foretree::BinnedAxisPredictor predictor;
    const std::vector<int> missing{9, 500, 8};
    predictor.build(foretree::PackedTreeBuilder::build(nodes, 1), missing);
    assert(predictor.available());
    std::vector<uint16_t> codes;
    std::vector<double> expected;
    for (uint16_t a : {4, 5, 8}) {
        for (uint16_t b : {299, 300, 500}) {
            codes.insert(codes.end(), {0, b, a});
            expected.push_back(a == 5 ? (b == 299 ? 7. : -2.) : -1.5);
        }
    }
    std::vector<double> output(expected.size() * 2, 1.);
    predictor.add(codes.data(), 3, expected.size(), 0.5, output.data() + 1, 2);
    for (size_t i = 0; i < expected.size(); ++i) {
        assert(predictor.predict(codes.data() + 3 * i) == expected[i]);
        assert(output[2 * i] == 1. && output[2 * i + 1] == 1. + 0.5 * expected[i]);
    }
    // Force the large-batch path through a padded shallow tree.
    std::vector<uint16_t> batch;
    for (int i = 0; i < 30; ++i) batch.insert(batch.end(), codes.begin(), codes.end());
    std::vector<double> predictions(batch.size() / 3);
    predictor.add(batch.data(), 3, predictions.size(), 1.0, predictions.data(), 1);
    for (size_t i = 0; i < predictions.size(); ++i)
        assert(predictions[i] == expected[i % expected.size()]);
    predictor.build(pair_packed, missing);
    assert(!predictor.available());
}
