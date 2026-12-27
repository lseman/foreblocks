#include "foretree/ensemble/forest.hpp"

#include <cassert>
#include <cmath>
#include <stdexcept>
#include <vector>

template <typename F>
void expect_invalid(F run) {
    try {
        run();
    } catch (const std::invalid_argument&) {
        return;
    }
    assert(false && "expected invalid_argument");
}

int main() {
    using namespace foretree;
    ForeForestConfig cfg;
    cfg.mode = ForeForestConfig::Mode::Bagging;
    cfg.threads = 3;
    cfg.n_estimators = 9;
    cfg.rf_oob = true;
    cfg.mode = ForeForestConfig::Mode::GBDT;
    expect_invalid([&] { ForeForest invalid(cfg); });
    cfg.mode = ForeForestConfig::Mode::Bagging;
    cfg.rf_row_subsample = 0.8;
    constexpr int n = 512;
    std::vector<double> x(n), y(n);
    for (int i = 0; i < n; ++i) {
        x[i] = i;
        y[i] = i < n / 2 ? -1.0 : 1.0;
    }
    for (int mode = 0; mode < 3; ++mode) {
        cfg.rf_bootstrap = mode != 0;
        cfg.rf_bootstrap_dedup = mode == 2;
        cfg.rf_parallel = false;
        ForeForest serial(cfg);
        serial.fit_complete(x, n, 1, y);
        cfg.rf_parallel = true;
        ForeForest parallel(cfg);
        parallel.fit_complete(x, n, 1, y);
        auto predictions = parallel.predict(x, n, 1);
        assert(predictions == serial.predict(x, n, 1));
        assert(parallel.oob_counts() == serial.oob_counts());
        assert(parallel.oob_score() == serial.oob_score());
        assert(predictions.front() < 0 && predictions.back() > 0);
        expect_invalid([&] { parallel.predict(x, n + 1, 1); });
        expect_invalid([&] { parallel.predict_margin(x, n + 1, 1); });
        expect_invalid([&] { parallel.predict_contrib(x, n + 1, 1); });
    }
    cfg.num_classes = 3;
    for (int i = 0; i < n; ++i) y[i] = i * 3 / n;
    cfg.rf_parallel = false;
    ForeForest serial(cfg);
    serial.fit_complete(x, n, 1, y);
    cfg.rf_parallel = true;
    ForeForest parallel(cfg);
    parallel.fit_complete(x, n, 1, y);
    assert(parallel.predict(x, n, 1) == serial.predict(x, n, 1));
    assert(parallel.oob_counts() == serial.oob_counts());
    assert(parallel.oob_score() == serial.oob_score());
    assert(parallel.oob_score() > 0.9);
}
