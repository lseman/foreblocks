#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>
#include <random>

#include "foretree/split/split_finder.hpp"

void check_unit_hessian_scan() {
    using namespace foretree::splitx;
    std::mt19937 rng(47);
    std::normal_distribution<double> normal;
    SplitContext ctx;
    constexpr int bins = 63;
    std::vector<double> g(bins), h(bins);
    std::vector<int> counts(bins);
    for (int trial = 0; trial < 300; ++trial) {
        const int missing = trial % 9;
        const double gm = missing ? normal(rng) : 0.0;
        ctx.Gp = gm;
        ctx.Cp = missing;
        for (int b = 0; b < bins; ++b) {
            counts[b] = rng() % 4;
            h[b] = counts[b];
            g[b] = counts[b] ? normal(rng) : 0.0;
            ctx.Gp += g[b];
            ctx.Cp += counts[b];
        }
        ctx.Hp = ctx.Cp;
        ctx.hyp.min_samples_leaf_ = 1 + trial % 20;
        ctx.hyp.lambda_ = trial % 3;
        ctx.hyp.min_child_weight_ = trial % 4;
        auto scan = [&](bool unit) {
            ctx.unit_hessian = unit;
            return scan_axis_hist_scalar(ctx, 0, g.data(), h.data(), counts.data(), bins, 0,
                                         trial % 2, 0.25, ctx.Cp, gm, missing, missing, missing != 0);
        };
        const auto reference = scan(false);
        const auto fast = scan(true);
        assert(reference.gain == fast.gain && reference.thr == fast.thr);
    }
}

void check_parallel_ties() {
    constexpr int n = 11;
    std::vector<int> features(n), counts(3 * n);
    std::vector<double> g(3 * n), h(3 * n);
    for (int f = 0; f < n; ++f) {
        features[f] = n - 1 - f;
        counts[3 * f] = counts[3 * f + 1] = 10;
        h[3 * f] = h[3 * f + 1] = 10;
        g[3 * f] = -2;
        g[3 * f + 1] = 2;
    }
    foretree::splitx::SplitContext ctx;
    ctx.P = n;
    ctx.B = 3;
    ctx.G = &g;
    ctx.H = &h;
    ctx.C = &counts;
    ctx.Hp = ctx.Cp = 20;
    ctx.active_features = &features;
    foretree::ParallelExecutor executor(3);
    ctx.executor = &executor;
    const auto winner = foretree::AxisSplitFinder{}.best_axis(ctx);
    assert(winner.feat == features.front() && winner.thr == 0);
}

int main() {
    check_unit_hessian_scan();
    check_parallel_ties();
    // Two features, two finite bins plus one missing bin each. Feature 0 has
    // the strongest split, but feature bagging selects feature 1 only.
    const std::vector<double> gradients = {-10.0, 10.0, 0.0, -2.0, 2.0, 0.0};
    const std::vector<double> hessians = {10.0, 10.0, 0.0, 10.0, 10.0, 0.0};
    const std::vector<int> counts = {10, 10, 0, 10, 10, 0};
    const std::vector<size_t> offsets = {0, 3, 6};
    const std::vector<int> finite_bins = {2, 2};
    const std::vector<int> missing_bins = {2, 2};
    const std::vector<int> active_features = {1};

    foretree::splitx::SplitContext context;
    context.G = &gradients;
    context.H = &hessians;
    context.C = &counts;
    context.P = 2;
    context.Gp = 0.0;
    context.Hp = 20.0;
    context.Cp = 20;
    context.variable_bins = true;
    context.feature_offsets = offsets.data();
    context.finite_bins_per_feat = finite_bins.data();
    context.missing_ids_per_feat = missing_bins.data();
    context.active_features = &active_features;
    context.hyp.min_samples_leaf_ = 1;
    context.hyp.min_child_weight_ = 0.0;

    const foretree::AxisSplitFinder finder;
    const auto split = finder.best_axis(context);
    assert(split.feat == 1);
    assert(split.thr == 0);

    // Categorical subset search must honor semantic feature types. Numerical
    // histogram bins are ordered intervals and cannot be partitioned as an
    // arbitrary set.
    const std::vector<foretree::FeatureType> numerical_types = {foretree::FeatureType::Numerical,
                                                                foretree::FeatureType::Numerical};
    context.feature_types = numerical_types.data();
    const foretree::CategoricalPartitionSplitFinder categorical_finder;
    const auto rejected = categorical_finder.best_categorical_partition(context);
    assert(!std::isfinite(rejected.gain));

    const std::vector<foretree::FeatureType> mixed_types = {foretree::FeatureType::Numerical,
                                                            foretree::FeatureType::Categorical};
    context.feature_types = mixed_types.data();
    const auto categorical = categorical_finder.best_categorical_partition(context);
    assert(categorical.feat == 1);
    assert(categorical.kind == foretree::splitx::SplitKind::CategoricalPartition);
}
