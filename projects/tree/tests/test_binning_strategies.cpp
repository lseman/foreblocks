// Invariants every binning strategy must hold, because bin codes are compared
// with thresholds (code <= t goes left) and edges are binary-searched:
// edges strictly increasing, codes monotone in the value, a continuous
// feature keeps most of its resolution, and each category of a low-cardinality
// feature gets its own bin.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "foretree/core/gradient_hist_system.hpp"

namespace {

using foretree::GradientHistogramSystem;
using foretree::HistogramConfig;

struct Binned {
    std::vector<double> edges;
    std::vector<int> codes;
    int missing = 0;
};

Binned bin(const std::string& method, const std::vector<double>& x, const std::vector<double>& g) {
    const int n = static_cast<int>(x.size());
    std::vector<double> h(x.size(), 1.0);
    HistogramConfig cfg;
    cfg.method = method;
    GradientHistogramSystem ghs(cfg);
    ghs.fit_bins(x.data(), n, 1, g.data(), h.data());
    Binned out;
    out.edges = ghs.feature_bins(0).edges;
    out.missing = ghs.total_bins(0) - 1;
    auto codes = ghs.prebin_dataset_compact(x.data(), n, 1);
    codes->visit_codes([&](auto c) { out.codes.assign(c.begin(), c.end()); });
    return out;
}

// Exercise a strided feature, overridden cuts, nonfinite values, partial
// batches, and the boundaries between chunks submitted to a model executor.
void check_parallel_binning(int bins) {
    constexpr int rows = 17011;
    constexpr int features = 3;
    foretree::EdgeSet edges;
    edges.edges_per_feat = {{-10, 0, 10}, {1, 2}, {}};
    for (int i = 0; i <= bins; ++i)
        edges.edges_per_feat[2].push_back(static_cast<double>(i * i));
    foretree::DataBinner binner(features);
    binner.register_edges("hist", edges);
    edges.edges_per_feat[1] = {-5, -3, 1, 9};
    binner.set_node_override("hist", 7, 1, edges.edges_per_feat[1]);

    std::vector<double> values(rows * features);
    std::vector<uint16_t> expected(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        const auto& cuts = edges.edges_per_feat[i % features];
        const int finite_bins = static_cast<int>(cuts.size()) - 1;
        double x = cuts[(i / features) % cuts.size()];
        switch (i % 11) {
            case 0: x = INFINITY; break;
            case 1: x = -INFINITY; break;
            case 2: x = NAN; break;
            case 3: x = std::nextafter(x, -INFINITY); break;
            case 4: x = std::nextafter(x, INFINITY); break;
        }
        values[i] = x;
        expected[i] = static_cast<uint16_t>(std::isfinite(x)
            ? std::upper_bound(cuts.begin() + 1, cuts.end() - 1, x) - (cuts.begin() + 1)
            : finite_bins);
    }
    foretree::ParallelExecutor pool(4);
    const auto encoded = binner.prebin_compact(values.data(), rows, features, "hist", 7, &pool);
    assert(encoded->to_u16() == expected);
}

int failures = 0;
void expect(bool ok, const std::string& method, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL [%s] %s\n", method.c_str(), what);
        ++failures;
    }
}

}  // namespace

int main() {
    {
        std::mt19937_64 rng(42);
        std::normal_distribution<double> normal;
        for (int n : {16383, 16384, 50001}) {
            std::vector<double> values(n);
            for (double& value : values) value = normal(rng);
            values[0] = -std::numeric_limits<double>::max();
            values[1] = std::numeric_limits<double>::max();
            values[2] = -0.0;
            values[3] = 0.0;
            values[4] = std::numeric_limits<double>::denorm_min();
            values[5] = values[6];
            auto expected = values;
            std::sort(expected.begin(), expected.end());
            foretree::sort_finite_quantiles(values);
            assert(values == expected);
        }
        std::vector<double> categories(20000);
        for (size_t i = 0; i < categories.size(); ++i) categories[i] = i % 3;
        auto bins = foretree::QuantileBinner{}.create_bins(categories, {}, {}, HistogramConfig{});
        assert(bins.stats.is_categorical && bins.stats.unique_count == 3);
    }

    check_parallel_binning(255);
    check_parallel_binning(257);
    // Exercise both halves of the search window at exact and adjacent cuts
    // for odd, even and power-of-two bin counts, in both storage widths.
    for (int bins : {2, 3, 4, 15, 16, 17, 254, 255, 256, 257, 511}) {
        std::vector<double> cuts;
        std::vector<double> probes;
        for (int i = 0; i <= bins; ++i) {
            const double cut = static_cast<double>(i * i);
            cuts.push_back(cut);
            probes.push_back(std::nextafter(cut, -INFINITY));
            probes.push_back(cut);
            probes.push_back(std::nextafter(cut, INFINITY));
        }
        foretree::DataBinner binner(1);
        foretree::EdgeSet edges;
        edges.edges_per_feat = {cuts};
        binner.register_edges("irregular", std::move(edges));
        const auto dataset = binner.prebin_compact(probes.data(), static_cast<int>(probes.size()), 1, "irregular");
        for (size_t i = 0; i < probes.size(); ++i) {
            const auto first_cut = cuts.begin() + 1;
            const auto expected = std::upper_bound(first_cut, cuts.end() - 1, probes[i]) - first_cut;
            assert(dataset->code(static_cast<int>(i), 0) == expected);
        }
    }

    const std::vector<std::string> methods = {"quantile", "hist",      "kmeans",
                                              "two_stage", "adaptive", "grad_aware",
                                              "categorical_gradient"};
    std::mt19937 rng(0);

    // Continuous feature; gradients from a noisy smooth target.
    const int n = 20000;
    std::vector<double> x(n), g(n);
    for (int i = 0; i < n; ++i) {
        x[i] = std::normal_distribution<double>()(rng);
        g[i] = -(std::sin(x[i]) + std::normal_distribution<double>(0, 0.5)(rng));
    }
    // Low-cardinality categorical feature whose category effects are not
    // ordered like the category values.
    const double effect[6] = {0.0, -1.6, 0.3, 2.2, -0.5, 1.0};
    std::vector<double> xc(12000), gc(12000);
    for (int i = 0; i < 12000; ++i) {
        xc[i] = i % 6;
        gc[i] = -(effect[i % 6] + std::normal_distribution<double>(0, 0.3)(rng));
    }

    for (const auto& method : methods) {
        const Binned b = bin(method, x, g);
        bool increasing = true;
        for (size_t i = 1; i < b.edges.size(); ++i)
            increasing = increasing && b.edges[i] > b.edges[i - 1];
        expect(increasing, method, "continuous: edges strictly increasing");

        std::vector<int> order(n);
        for (int i = 0; i < n; ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](int a, int c) { return x[a] < x[c]; });
        bool monotone = true;
        for (int k = 1; k < n; ++k)
            monotone = monotone && b.codes[order[k]] >= b.codes[order[k - 1]];
        expect(monotone, method, "continuous: codes monotone in value");

        std::map<int, int> count;
        for (int c : b.codes) count[c]++;
        int largest = 0;
        for (auto& [code, k] : count) largest = std::max(largest, k);
        expect(count.size() >= 16, method, "continuous: at least 16 bins used");
        expect(largest <= n / 4, method, "continuous: no bin holds a quarter of the rows");

        const Binned bc = bin(method, xc, gc);
        std::map<int, std::set<int>> categories_per_code;
        for (int i = 0; i < 12000; ++i) categories_per_code[bc.codes[i]].insert(static_cast<int>(xc[i]));
        bool separate = categories_per_code.size() == 6;
        for (auto& [code, cats] : categories_per_code) separate = separate && cats.size() == 1;
        expect(separate, method, "categorical: one bin per category");
    }
    if (failures)
        std::fprintf(stderr, "%d invariant violations\n", failures);
    assert(failures == 0);
    return 0;
}
