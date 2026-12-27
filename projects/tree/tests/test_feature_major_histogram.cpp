#include <cassert>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "foretree/core/histogram_kernel.hpp"

int main() {
    // Three rows, two columns in feature-major order.
    const std::vector<uint8_t> codes = {0, 1, 0, 1, 0, 1};
    const std::vector<double> gradients = {1.0, 2.0, 3.0};
    const std::vector<double> hessians(3, 1.0);
    const std::vector<int> features = {0, 1};
    const std::vector<size_t> offsets = {0, 3, 6};
    const std::vector<int> missing = {2, 2};
    std::vector<double> histogram_gradients(6, 0.0);
    std::vector<double> histogram_hessians(6, 0.0);
    std::vector<int> histogram_counts(6, 0);
    foretree::ParallelExecutor executor(2);

    foretree::dispatch_feature_major_histogram(
        true, std::span<const uint8_t>(codes), 3, 3, [](int position) { return position; },
        std::span<const int>(features), std::span<const size_t>(offsets), std::span<const int>(missing),
        std::span<const double>(gradients), std::span<const double>(hessians),
        foretree::HistogramOutputView{histogram_gradients, histogram_hessians, histogram_counts}, executor);

    assert(histogram_gradients == std::vector<double>({4.0, 2.0, 0.0, 2.0, 4.0, 0.0}));
    assert(histogram_counts == std::vector<int>({2, 1, 0, 1, 2, 0}));
    assert(histogram_hessians == std::vector<double>({2.0, 1.0, 0.0, 1.0, 2.0, 0.0}));

    // Seeded outputs, repeated rows and out-of-range codes exercise both
    // direct and packed accumulation, including row-block reduction.
    constexpr int n = 70000;
    std::vector<uint16_t> wide(n);
    std::vector<double> g(n), h(n);
    for (int i = 0; i < n; ++i) {
        wide[i] = i % 257;
        g[i] = (i % 13 - 6) * 0.25;
        h[i] = (i % 5 + 1) * 0.125;
    }
    const std::vector<int> feature{0}, miss{251};
    const std::vector<size_t> offset{0, 252};
    for (int size : {4, 5, 6, 7, 5000, n}) {
        std::vector<double> hg(252, 1.0), hh(252, 2.0);
        std::vector<int> hc(252, 3);
        auto expected_g = hg;
        auto expected_h = hh;
        auto expected_c = hc;
        auto row_at = [](int i) { return (i / 2) * 2; };
        for (int i = 0; i < size; ++i) {
            const int row = row_at(i);
            const int bin = std::min<int>(wide[row], miss[0]);
            expected_g[bin] += g[row];
            expected_h[bin] += h[row];
            ++expected_c[bin];
        }
        foretree::dispatch_feature_major_histogram(false, std::span<const uint16_t>(wide), n, size, row_at,
            feature, offset, miss, g, h, {hg, hh, hc}, executor);
        assert(hg == expected_g && hh == expected_h && hc == expected_c);

        std::fill(hg.begin(), hg.end(), 1.0);
        std::fill(hc.begin(), hc.end(), 3);
        foretree::dispatch_feature_major_histogram(true, std::span<const uint16_t>(wide), n, size, row_at,
            feature, offset, miss, g, h, {hg, hh, hc}, executor);
        assert(hg == expected_g && hc == expected_c);
        for (size_t b = 0; b < hc.size(); ++b) assert(hh[b] == hc[b]);
    }
}
