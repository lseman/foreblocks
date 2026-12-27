#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(TREE_ENABLE_STDEXEC)
#    include <exec/static_thread_pool.hpp>
#    include <stdexec/execution.hpp>
#    ifdef FORETREE_EXEC_USE_CUDA
#        include <nvexec/stream_context.cuh>
#    endif
#endif

#include "foretree/core/gradient_hist_system.hpp"
#include "foretree/core/ordered_categorical.hpp"
#include "foretree/ensemble/multiclass.hpp"
#include "foretree/split/split_engine.hpp"
#include "foretree/tree/unified_tree.hpp"
#ifdef FORETREE_HAS_CUDA
#    include "foretree/gpu/gpu_trainer.hpp"
#endif

namespace foretree {

// ============================================================================
// Execution Context
// ============================================================================
namespace execx {

#if defined(TREE_ENABLE_STDEXEC)
struct Context {
#    ifdef FORETREE_EXEC_USE_CUDA
    nvexec::stream_context cuda_ctx;
    auto scheduler() {
        return cuda_ctx.get_scheduler();
    }
#    else
    exec::static_thread_pool pool;
    explicit Context(unsigned threads = std::thread::hardware_concurrency()) : pool(threads ? threads : 1) {}
    auto scheduler() {
        return pool.get_scheduler();
    }
#    endif
};

template <class F> inline void bulk(Context& ctx, int n, F&& fn) {
    if (n <= 0)
        return;
    if (n == 1) {
        fn(0);
        return;
    }

    auto snd = stdexec::bulk(stdexec::schedule(ctx.scheduler()),
                             stdexec::par, // <-- new required argument
                             static_cast<std::size_t>(n),
                             [f = std::forward<F>(fn)](std::size_t i) mutable { f(static_cast<int>(i)); });

    stdexec::sync_wait(std::move(snd));
}
template <class F> inline void bulk_iota(Context& ctx, int n, F&& fn) {
    bulk(ctx, n, std::forward<F>(fn));
}
#else
struct Context {
    explicit Context(unsigned threads = std::thread::hardware_concurrency()) : threads_(threads ? threads : 1U) {}
    unsigned threads_ = 1U;
};

template <class F> inline void bulk(Context&, int n, F&& fn) {
    if (n <= 0)
        return;
    for (int i = 0; i < n; ++i)
        fn(i);
}

template <class F> inline void bulk_iota(Context& ctx, int n, F&& fn) {
    bulk(ctx, n, std::forward<F>(fn));
}
#endif

} // namespace execx

// ============================================================================
// ForeForest Configuration
// ============================================================================
struct ForeForestConfig {
    enum class Mode { Bagging, GBDT, FWBoost } mode = Mode::Bagging;
    // Auto: whole-tree GPU training when a CUDA device is present, the
    // configuration supports it and the data is large enough to benefit;
    // otherwise CPU. CUDA: GPU training when supported (else CPU, reported by
    // gpu_fallback_reason()). CPU: never train trees on the GPU.
    enum class Device { CPU, CUDA, Auto } device = Device::Auto;
#ifdef FORETREE_HAS_CUDA
    bool enable_cuda_backend = true; // Enabled by default when compiled with CUDA
#else
    bool enable_cuda_backend = false; // Explicitly enable or disable CUDA histogram backend
#endif
    enum class Objective {
        SquaredError,
        BinaryLogloss,
        BinaryFocalLoss,
        HuberError,
        QuantileError
    } objective = Objective::SquaredError;
    double quantile_tau = 0.5;                    // Quantile regression level (0-1)
    int num_classes = 1;                          // >1 => multiclass C-1 output
    double scale_pos_weight = 1.0;                // Weight for positive class in binary
    ClassWeight class_weight = ClassWeight::None; // Class balancing strategy
    std::vector<double> custom_class_weights;     // Manual weights with class_weight=None, one per class

    int n_estimators = 100;
    double learning_rate = 0.1;
    uint64_t rng_seed = 123456789ULL;

    double focal_gamma = 2.0; // For BinaryFocalLoss
    double huber_delta = 1.0; // For HuberError

    HistogramConfig hist_cfg{};
    TreeConfig tree_cfg{};
    GpuNeuralLeafConfig neural_cfg{};

    double colsample_bytree = 1.0;
    double colsample_bynode = 1.0;

    // Bagging
    double rf_row_subsample = 1.0;
    bool rf_bootstrap = true;
    bool rf_bootstrap_dedup = false;
    bool rf_parallel = true;
    bool rf_oob = false;

    // Exclusive Feature Bundling (EFB) for sparse/high-cardinality inputs
    bool efb_enabled = false;
    double efb_sparse_threshold = 0.2;
    int efb_min_nonzero = 10;
    double efb_max_conflict_rate = 0.0; // Allowed conflict rate for EFB

    // Leakage-resistant ordered target statistics for categorical columns.
    bool ordered_categorical_enabled = false;
    std::vector<int> categorical_features;
    int ordered_categorical_permutations = 1;
    double ordered_categorical_prior = 0.0;
    double ordered_categorical_prior_weight = 1.0;

    // Permutation-prefix boosting. Each boosting round grows the eligible
    // prefix until the complete training set participates.
    bool ordered_boosting_enabled = false;
    double ordered_boosting_min_prefix = 0.2;

    // Boosting
    double gbdt_row_subsample = 1.0;
    bool gbdt_use_subsample = false;
    bool early_stopping_enabled = false;
    int early_stopping_rounds = 20;
    double early_stopping_min_delta = 0.0;
    bool track_train_metric = false;

    // Quantized training (as in LightGBM's use_quantized_grad): per tree,
    // gradients/hessians are stochastically rounded to `quantized_gradient_bits`
    // levels for CPU histogram construction, which is ~1.1-1.8x faster.
    // Split gains use the quantized sums; node totals and leaf values stay
    // exact. Bits in [2, 8].
    bool quantized_gradients = false;
    int quantized_gradient_bits = 8;

    // Custom metric callback for early stopping
    CustomMetricConfig custom_metric_config;

    // Frank-Wolfe / LPBoost-inspired boosting
    bool fw_use_subsample = true;
    double fw_row_subsample = 0.8;
    double fw_nu = 0.05;
    int fw_line_search_points = 12;
    double fw_alpha_max = 3.0;
    double fw_alpha_tol = 1e-8;

    // DART
    bool dart_enabled = false;
    double dart_drop_rate = 0.1;
    int dart_max_drop = 3;
    bool dart_normalize = true;
    bool dart_one_drop_min = true;

    // Oblique splits (k-feature ridge regression)
    bool oblique_enabled = false;
    int oblique_k_features = 6;
    int oblique_newton_steps = 1;
    double oblique_ridge = 1e-3;
    double oblique_l1 = 0.0;
    double axis_vs_oblique_guard = 1.02;  // if axis_gain * guard >= oblique_gain, keep axis
    ObliqueMode oblique_mode = ObliqueMode::Off;

    int threads = 0;
};

// ============================================================================
// ForeForest
// ============================================================================
class ForeForest {
public:
    explicit ForeForest(ForeForestConfig cfg)
        : cfg_(std::move(cfg)), rng_(cfg_.rng_seed), ghs_(std::make_unique<GradientHistogramSystem>(cfg_.hist_cfg)),
          executor_(std::make_shared<ParallelExecutor>(static_cast<unsigned>(
              cfg_.threads > 0 ? cfg_.threads : static_cast<int>(std::thread::hardware_concurrency())))),
#ifndef FORETREE_EXEC_USE_CUDA
          ctx_((unsigned)(cfg_.threads > 0 ? cfg_.threads : (int)std::thread::hardware_concurrency()))
#else
          ctx_()
#endif
    {
        validate_config_();
    }

    // Set raw matrix for exact splits (optional, different from neural matrix)
    void set_raw_matrix(const double* Xraw, const uint8_t* Xmiss_or_null) {
        Xraw_exact_ = Xraw;
        Xmiss_exact_ = Xmiss_or_null;
    }

    // Set raw matrix for neural leaves (typically the same as training data)
    void set_raw_for_neural(const double* Xraw, const uint8_t* Xmiss) {
        Xraw_neural_ = Xraw;
        Xmiss_neural_ = Xmiss;
    }

    int num_classes() const {
        return cfg_.num_classes;
    }

    void fit_complete(const double* X, int N, int P, const double* y) {
        fit_complete(X, N, P, y, nullptr, 0, 0, nullptr);
    }

    void fit_complete(const double* X, int N, int P, const double* y, const double* X_valid, int N_valid, int P_valid,
                      const double* y_valid) {
        if (!X || !y)
            throw std::invalid_argument("ForeForest: null X or y");
        if (N <= 0 || P <= 0)
            throw std::invalid_argument("ForeForest: invalid N or P");
        const bool has_valid = (X_valid != nullptr || y_valid != nullptr || N_valid > 0 || P_valid > 0);
        if (has_valid) {
            if (!X_valid || !y_valid)
                throw std::invalid_argument("ForeForest: validation X/y must both be provided");
            if (N_valid <= 0 || P_valid <= 0)
                throw std::invalid_argument("ForeForest: invalid validation N/P");
            if (P_valid != P)
                throw std::invalid_argument("ForeForest: validation P mismatch");
        }

        if (cfg_.num_classes > 2) {
            const auto valid_label = [this](double label) {
                return label >= 0 && label < cfg_.num_classes && label == std::floor(label);
            };
            if (!std::all_of(y, y + N, valid_label) ||
                (has_valid && !std::all_of(y_valid, y_valid + N_valid, valid_label)))
                throw std::invalid_argument("Multiclass labels must be integer class indices in [0, num_classes)");
        }
        if (cfg_.objective == ForeForestConfig::Objective::BinaryFocalLoss) {
            const auto binary_label = [](double value) { return value == 0.0 || value == 1.0; };
            if (!std::all_of(y, y + N, binary_label) ||
                (has_valid && !std::all_of(y_valid, y_valid + N_valid, binary_label)))
                throw std::invalid_argument("BinaryFocalLoss requires targets in {0, 1}");
        }

        N_ = N;
        original_P_ = P;
        size_executor_for_(N, P);

        ordered_categorical_encoder_.reset();
        ordered_categorical_active_ = false;
        std::vector<double> X_fit_ordered;
        std::vector<double> X_valid_ordered;
        const double* X_preprocessed = X;
        const double* X_valid_preprocessed = X_valid;
        int P_preprocessed = P;
        if (cfg_.ordered_categorical_enabled) {
            OrderedCategoricalConfig categorical_config;
            categorical_config.enabled = true;
            categorical_config.features = cfg_.categorical_features;
            categorical_config.permutations = cfg_.ordered_categorical_permutations;
            categorical_config.prior = cfg_.ordered_categorical_prior;
            categorical_config.prior_weight = cfg_.ordered_categorical_prior_weight;
            categorical_config.seed = cfg_.rng_seed;
            X_fit_ordered = ordered_categorical_encoder_.fit_transform(X, N, P, y, std::move(categorical_config));
            P_preprocessed = ordered_categorical_encoder_.output_feature_count();
            X_preprocessed = X_fit_ordered.data();
            ordered_categorical_active_ = true;
            if (has_valid) {
                X_valid_ordered = ordered_categorical_encoder_.transform(X_valid, N_valid, P_valid);
                X_valid_preprocessed = X_valid_ordered.data();
            }
        }

        reset_efb_state_();
        ordered_boosting_order_.clear();
        if (cfg_.ordered_boosting_enabled) {
            ordered_boosting_order_.resize(static_cast<size_t>(N));
            std::iota(ordered_boosting_order_.begin(), ordered_boosting_order_.end(), 0);
            std::mt19937_64 ordered_generator(cfg_.rng_seed ^ 0xD1B54A32D192ED03ULL);
            std::shuffle(ordered_boosting_order_.begin(), ordered_boosting_order_.end(), ordered_generator);
        }
        efb_input_dim_ = P_preprocessed;
        maybe_build_efb_plan_(X_preprocessed, N, P_preprocessed);

        int P_eff = P_preprocessed;
        const double* X_fit = X_preprocessed;
        const double* X_valid_fit = X_valid_preprocessed;
        int P_valid_eff = has_valid ? P_preprocessed : 0;
        std::vector<double> X_fit_efb;
        std::vector<double> X_valid_efb;

        if (efb_active_) {
            X_fit_efb = transform_with_efb_(X_preprocessed, N, P_preprocessed);
            P_eff = efb_output_dim_();
            X_fit = X_fit_efb.data();

            if (has_valid) {
                X_valid_efb = transform_with_efb_(X_valid_preprocessed, N_valid, P_preprocessed);
                X_valid_fit = X_valid_efb.data();
                P_valid_eff = P_eff;
            }
        }
        P_ = P_eff;

        // Store raw matrix for neural leaves (training data)
        set_raw_for_neural(X, nullptr);

        // Loss-specific starting margin.
        base_score_ = compute_base_score_(y, N);

        // Fit binning
        std::vector<double> init_g(N), init_h(N);
        compute_grad_hess_(y, N, base_score_, init_g, init_h);
        ghs_->fit_bins(X_fit, N, P_eff, init_g.data(), init_h.data());

        // Pre-bin once into the narrowest representation and retain that
        // representation throughout tree growth and inference.
        compact_codes_ = ghs_->prebin_matrix_compact(X_fit, N, P_eff);
        miss_id_ = ghs_->binner()->missing_bin_id("hist");
#ifdef FORETREE_HAS_CUDA
        const bool request_cuda = cfg_.enable_cuda_backend || cfg_.device == ForeForestConfig::Device::CUDA ||
                                  (cfg_.device == ForeForestConfig::Device::Auto && cuda::is_available());
        cuda_histogram_engine_.reset();
        if (request_cuda && !cuda::is_available())
            throw std::runtime_error("ForeForest: no CUDA device is available");
        // Whole-tree GPU training keeps its own device copy of the data; the
        // hybrid histogram engine would be an unused second copy.
        if (request_cuda && !gpu_training_supported_())
            cuda_histogram_engine_ = std::make_unique<cuda::CudaHistogramEngine>(*compact_codes_);
#else
        if (cfg_.enable_cuda_backend || cfg_.device == ForeForestConfig::Device::CUDA) {
            throw std::invalid_argument("ForeForest: CUDA requested but TREE_ENABLE_CUDA_BACKEND is "
                                        "disabled");
        }
#endif
        gpu_fallback_reason_.clear();
#ifdef FORETREE_HAS_CUDA
        training_backend_ = cuda_histogram_engine_ ? "cpu+cuda-histograms" : "cpu";
        if (cfg_.device == ForeForestConfig::Device::CUDA) {
            if (const char* blocker = gpu_training_blocker_())
                gpu_fallback_reason_ = blocker;
        }
#else
        training_backend_ = "cpu";
#endif
        QuantizedDatasetPtr valid_codes;
        if (has_valid) {
            valid_codes = ghs_->prebin_matrix_compact(X_valid_fit, N_valid, P_valid_eff);
        }

        // Gradient buffers
        std::vector<double> g(N), h(N, 1.0);

        oob_counts_.clear();
        oob_predictions_.clear();
        oob_score_ = std::numeric_limits<double>::quiet_NaN();
        trees_.clear();
        tree_weights_.clear();
        train_metric_history_.clear();
        valid_metric_history_.clear();
        best_iteration_ = 0;
        best_score_ = std::numeric_limits<double>::infinity();
        early_stopped_ = false;
        trees_.reserve(cfg_.n_estimators);
        tree_weights_.reserve(cfg_.n_estimators);
        train_metric_history_.reserve(cfg_.n_estimators);
        valid_metric_history_.reserve(cfg_.n_estimators);

        if (cfg_.mode == ForeForestConfig::Mode::Bagging) {
            train_bagging_(g, h, y);
            if (cfg_.rf_oob) compute_oob_(y, X_fit);
            if (has_valid) {
                auto valid_margin = predict_from_binned_(*valid_codes, N_valid, P_eff, X_valid_fit);
                valid_metric_history_.push_back(compute_metric_from_margin_(valid_margin, y_valid, N_valid));
                best_iteration_ = size();
                best_score_ = valid_metric_history_.back();
            } else {
                best_iteration_ = size();
            }
        } else if (cfg_.mode == ForeForestConfig::Mode::GBDT) {
            train_gbdt_(g, h, y, valid_codes.get(), N_valid, y_valid, X_valid_fit);
        } else {
            train_fwboost_(g, h, y, valid_codes.get(), N_valid, y_valid, X_valid_fit);
        }
        // OOB scoring and boosting have finished consuming the training set.
#ifdef FORETREE_HAS_CUDA
        cuda_histogram_engine_.reset();
#endif
        compact_codes_.reset();
        std::vector<int32_t>().swap(gradients_quantized_);
        std::vector<int>().swap(ordered_boosting_order_);
    }

    void fit_complete(const std::vector<double>& X, int N, int P, const std::vector<double>& y) {
        if ((int)X.size() != N * P)
            throw std::invalid_argument("ForeForest: X.size != N*P");
        if ((int)y.size() != N)
            throw std::invalid_argument("ForeForest: y.size != N");
        fit_complete(X.data(), N, P, y.data());
    }

    void fit_complete(const std::vector<double>& X, int N, int P, const std::vector<double>& y,
                      const std::vector<double>& X_valid, int N_valid, int P_valid,
                      const std::vector<double>& y_valid) {
        if ((int)X.size() != N * P)
            throw std::invalid_argument("ForeForest: X.size != N*P");
        if ((int)y.size() != N)
            throw std::invalid_argument("ForeForest: y.size != N");
        if ((int)X_valid.size() != N_valid * P_valid)
            throw std::invalid_argument("ForeForest: X_valid.size != N_valid*P_valid");
        if ((int)y_valid.size() != N_valid)
            throw std::invalid_argument("ForeForest: y_valid.size != N_valid");
        fit_complete(X.data(), N, P, y.data(), X_valid.data(), N_valid, P_valid, y_valid.data());
    }

    std::vector<double> predict(const double* X, int N, int P) const {
        return predict_input_(X, N, P, true);
    }

    std::vector<double> predict(const std::vector<double>& X, int N, int P) const {
        validate_prediction_size_(X, N, P);
        return predict(X.data(), N, P);
    }

    std::vector<double> predict_margin(const double* X, int N, int P) const {
        return predict_input_(X, N, P, false);
    }

    std::vector<double> predict_margin(const std::vector<double>& X, int N, int P) const {
        validate_prediction_size_(X, N, P);
        return predict_margin(X.data(), N, P);
    }

    std::vector<double> predict_contrib(const double* X, int N, int P) const {
        if (!ghs_->binner())
            throw std::runtime_error("ForeForest: model not fitted");
        if (bagging_outputs_() > 1)
            throw std::runtime_error("TreeSHAP is unsupported for normalized multiclass bagging");
        if (efb_active_ || ordered_categorical_active_) {
            throw std::runtime_error("ForeForest: TreeSHAP is not supported with transformed categorical/EFB features");
        }
        if (P != P_)
            throw std::invalid_argument("ForeForest: P mismatch");

        auto pr = ghs_->prebin_matrix(X, N, P);
        int K_ = std::max(cfg_.num_classes - 1, 1);

        if (K_ <= 1) {
            // Scalar path: P+1 contributions
            std::vector<double> out(static_cast<size_t>(N) * static_cast<size_t>(P + 1), 0.0);
            std::vector<double> contrib;

            for (size_t t = 0; t < trees_.size(); ++t) {
                const double wt = tree_weights_[t];
                contrib = trees_[t].predict_contrib(*pr.first, N, P, X);
                for (size_t i = 0; i < out.size(); ++i)
                    out[i] += wt * contrib[i];
            }

            if (cfg_.mode == ForeForestConfig::Mode::Bagging && !trees_.empty()) {
                const double invT = 1.0 / static_cast<double>(trees_.size());
                for (double& v : out)
                    v *= invT;
            } else if (cfg_.mode == ForeForestConfig::Mode::GBDT || cfg_.mode == ForeForestConfig::Mode::FWBoost) {
                for (int i = 0; i < N; ++i) {
                    out[static_cast<size_t>(i) * static_cast<size_t>(P + 1) + static_cast<size_t>(P)] += base_score_;
                }
            }

            return out;
        }

        // Multiclass: K*(P+1) per sample
        std::vector<double> out(static_cast<size_t>(N) * static_cast<size_t>(K_) * static_cast<size_t>(P + 1), 0.0);
        std::vector<double> contrib;

        for (size_t t = 0; t < trees_.size(); ++t) {
            const double wt = tree_weights_[t];
            int tree_class = static_cast<int>(t) % K_; // round-robin
            contrib = trees_[t].predict_contrib(*pr.first, N, P, X);
            // Accumulate into class tree_class's SHAP block
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j <= P; ++j) {
                    size_t out_idx = static_cast<size_t>(i) * static_cast<size_t>(K_) * static_cast<size_t>(P + 1) +
                                     static_cast<size_t>(tree_class) * static_cast<size_t>(P + 1) +
                                     static_cast<size_t>(j);
                    out[out_idx] +=
                        wt * contrib[static_cast<size_t>(i) * static_cast<size_t>(P + 1) + static_cast<size_t>(j)];
                }
            }
        }

        if (cfg_.mode == ForeForestConfig::Mode::Bagging && !trees_.empty()) {
            const double invT = 1.0 / static_cast<double>(trees_.size());
            for (double& v : out)
                v *= invT;
        } else if (cfg_.mode == ForeForestConfig::Mode::GBDT || cfg_.mode == ForeForestConfig::Mode::FWBoost) {
            // Add base_score to bias (last element) of each class
            for (int i = 0; i < N; ++i) {
                for (int c = 0; c < K_; ++c) {
                    size_t bias_idx = static_cast<size_t>(i) * static_cast<size_t>(K_) * static_cast<size_t>(P + 1) +
                                      static_cast<size_t>(c) * static_cast<size_t>(P + 1) + static_cast<size_t>(P);
                    out[bias_idx] += base_score_;
                }
            }
        }

        return out;
    }

    std::vector<double> predict_contrib(const std::vector<double>& X, int N, int P) const {
        validate_prediction_size_(X, N, P);
        return predict_contrib(X.data(), N, P);
    }

    std::vector<double> feature_importance_gain() const {
        std::vector<double> agg(P_, 0.0);
        for (size_t t = 0; t < trees_.size(); ++t) {
            const double wt = tree_weights_[t];
            const auto& g = trees_[t].feature_importance_gain();
            const int m = std::min<int>(P_, (int)g.size());
            for (int j = 0; j < m; ++j)
                agg[j] += wt * g[j];
        }
        return agg;
    }
    // Cover: sum of hessian (weight) at nodes using each feature, weighted by
    // tree weight
    std::vector<double> feature_importance_cover() const {
        std::vector<double> agg(P_, 0.0);
        for (size_t t = 0; t < trees_.size(); ++t) {
            const double wt = tree_weights_[t];
            const auto& c = trees_[t].feature_importance_cover();
            const int m = std::min<int>(P_, (int)c.size());
            for (int j = 0; j < m; ++j)
                agg[j] += wt * c[j];
        }
        return agg;
    }
    // Frequency: count of splits using each feature, weighted by tree weight
    std::vector<int> feature_importance_frequency() const {
        std::vector<int> agg(P_, 0);
        for (size_t t = 0; t < trees_.size(); ++t) {
            const double wt = tree_weights_[t];
            const auto& f = trees_[t].feature_importance_frequency();
            const int m = std::min<int>(P_, (int)f.size());
            for (int j = 0; j < m; ++j)
                agg[j] += static_cast<int>(wt * f[j]);
        }
        return agg;
    }

    const std::vector<int>& oob_counts() const { return oob_counts_; }
    const std::vector<double>& oob_predictions() const { return oob_predictions_; }
    double oob_score() const { return oob_score_; }

    int size() const {
        return (int)trees_.size();
    }

    // Return the packed tree at the given index.
    const PackedTree& get_packed_tree(int index) const {
        if (index < 0 || index >= (int)trees_.size())
            throw std::out_of_range(
                "ForeForest::get_packed_tree: index out of range");
        return trees_[static_cast<size_t>(index)].get_packed_tree();
    }

    const std::vector<double>& train_metric_history() const {
        return train_metric_history_;
    }
    const std::vector<double>& valid_metric_history() const {
        return valid_metric_history_;
    }
    // Which trainer ran in the last fit: "gpu" (whole-tree GPU training),
    // "cpu+cuda-histograms" (CPU trees, large histograms on the GPU) or "cpu".
    const std::string& training_backend() const {
        return training_backend_;
    }
    // Why device == CUDA fell back to the CPU trainer in the last fit (empty
    // when it did not).
    const std::string& gpu_fallback_reason() const {
        return gpu_fallback_reason_;
    }

    int best_iteration() const {
        return best_iteration_;
    }
    double best_score() const {
        return best_score_;
    }
    bool early_stopped() const {
        return early_stopped_;
    }
    std::string eval_metric_name() const {
        if (cfg_.num_classes > 2)
            return "multiclass_logloss";
        if (cfg_.objective == ForeForestConfig::Objective::BinaryLogloss)
            return "logloss";
        if (cfg_.objective == ForeForestConfig::Objective::BinaryFocalLoss)
            return "focal_loss";
        if (cfg_.objective == ForeForestConfig::Objective::HuberError)
            return "huber_loss";
        if (cfg_.objective == ForeForestConfig::Objective::QuantileError)
            return "quantile_loss";
        return "mse";
    }

    void clear() {
        oob_counts_.clear();
        oob_predictions_.clear();
        oob_score_ = std::numeric_limits<double>::quiet_NaN();
        trees_.clear();
        tree_weights_.clear();
        compact_codes_.reset();
#ifdef FORETREE_HAS_CUDA
        cuda_histogram_engine_.reset();
#endif
        train_metric_history_.clear();
        valid_metric_history_.clear();
        best_iteration_ = 0;
        best_score_ = std::numeric_limits<double>::infinity();
        early_stopped_ = false;
        N_ = P_ = original_P_ = 0;
        base_score_ = 0.0;
        Xraw_exact_ = nullptr;
        Xmiss_exact_ = nullptr;
        Xraw_neural_ = nullptr;
        Xmiss_neural_ = nullptr;
        reset_efb_state_();
        ordered_categorical_encoder_.reset();
        ordered_categorical_active_ = false;
        ordered_boosting_order_.clear();
        ghs_ = std::make_unique<GradientHistogramSystem>(cfg_.hist_cfg);
    }

private:
    static void validate_prediction_size_(const std::vector<double>& X, int N, int P) {
        if (N < 0 || P <= 0 || static_cast<size_t>(N) > std::numeric_limits<size_t>::max() / P ||
            X.size() != static_cast<size_t>(N) * P)
            throw std::invalid_argument("ForeForest: prediction X.size must equal N*P");
    }

    void validate_config_() {
        if (cfg_.rf_oob && cfg_.mode != ForeForestConfig::Mode::Bagging)
            throw std::invalid_argument("rf_oob requires bagging");
        if (cfg_.rf_oob && cfg_.ordered_categorical_enabled)
            throw std::invalid_argument("OOB scoring cannot use target-encoded categorical features");
        if (bagging_outputs_() > 1 && cfg_.tree_cfg.neural_leaf.enabled)
            throw std::invalid_argument("Multiclass bagging requires constant leaves");
        if (cfg_.mode == ForeForestConfig::Mode::Bagging &&
            (cfg_.n_estimators <= 0 || cfg_.n_estimators > std::numeric_limits<int>::max() / bagging_outputs_()))
            throw std::invalid_argument("Invalid number of bagging trees");
#ifndef FORETREE_HAS_CUDA
        if (cfg_.enable_cuda_backend || cfg_.device == ForeForestConfig::Device::CUDA) {
            throw std::invalid_argument("ForeForest: CUDA requested but TREE_ENABLE_CUDA_BACKEND is "
                                        "disabled");
        }
#endif
        cfg_.dart_drop_rate = std::clamp(cfg_.dart_drop_rate, 0.0, 1.0);
        cfg_.dart_max_drop = std::max(0, cfg_.dart_max_drop);

        if (cfg_.dart_enabled && cfg_.dart_max_drop == 0 && cfg_.dart_one_drop_min) {
            cfg_.dart_max_drop = 1;
        }

        cfg_.colsample_bytree = std::clamp(cfg_.colsample_bytree, 0.0, 1.0);
        cfg_.colsample_bynode = std::clamp(cfg_.colsample_bynode, 0.0, 1.0);
        cfg_.rf_row_subsample = std::clamp(cfg_.rf_row_subsample, 0.0, 1.0);
        cfg_.gbdt_row_subsample = std::clamp(cfg_.gbdt_row_subsample, 0.0, 1.0);
        cfg_.fw_row_subsample = std::clamp(cfg_.fw_row_subsample, 0.0, 1.0);
        cfg_.fw_nu = std::max(0.0, cfg_.fw_nu);
        cfg_.fw_line_search_points = std::max(2, cfg_.fw_line_search_points);
        cfg_.fw_alpha_max = std::max(0.0, cfg_.fw_alpha_max);
        cfg_.fw_alpha_tol = std::max(0.0, cfg_.fw_alpha_tol);
        cfg_.early_stopping_rounds = std::max(1, cfg_.early_stopping_rounds);
        cfg_.early_stopping_min_delta = std::max(0.0, cfg_.early_stopping_min_delta);
        cfg_.efb_sparse_threshold = std::clamp(cfg_.efb_sparse_threshold, 0.0, 1.0);
        cfg_.efb_min_nonzero = std::max(1, cfg_.efb_min_nonzero);
        cfg_.efb_max_conflict_rate = std::clamp(cfg_.efb_max_conflict_rate, 0.0, 1.0);
        cfg_.ordered_categorical_permutations = std::max(1, cfg_.ordered_categorical_permutations);
        cfg_.ordered_categorical_prior_weight = std::max(1e-12, cfg_.ordered_categorical_prior_weight);
        cfg_.ordered_boosting_min_prefix = std::clamp(cfg_.ordered_boosting_min_prefix, 0.01, 1.0);
        bool is_binary = (cfg_.objective == ForeForestConfig::Objective::BinaryLogloss ||
                          cfg_.objective == ForeForestConfig::Objective::BinaryFocalLoss);
        if (cfg_.objective == ForeForestConfig::Objective::BinaryFocalLoss) {
            if (!std::isfinite(cfg_.focal_gamma) || cfg_.focal_gamma < 0.0)
                throw std::invalid_argument("focal_gamma must be finite and nonnegative");
            if (cfg_.num_classes > 2)
                throw std::invalid_argument("BinaryFocalLoss requires binary targets");
        }
        if (!cfg_.custom_class_weights.empty() && cfg_.class_weight == ClassWeight::None) {
            if (cfg_.custom_class_weights.size() != static_cast<size_t>(std::max(2, cfg_.num_classes)) ||
                !std::all_of(cfg_.custom_class_weights.begin(), cfg_.custom_class_weights.end(),
                             [](double w) { return std::isfinite(w) && w >= 0; }))
                throw std::invalid_argument("custom_class_weights requires one finite nonnegative weight per class");
        }
        if (is_binary && cfg_.mode != ForeForestConfig::Mode::GBDT) {
            throw std::invalid_argument("ForeForest: Binary objectives require GBDT mode");
        }
        if (cfg_.tree_cfg.goss.enabled && cfg_.mode != ForeForestConfig::Mode::GBDT) {
            throw std::invalid_argument("ForeForest: GOSS currently supports GBDT mode only");
        }
        if (cfg_.mode == ForeForestConfig::Mode::FWBoost &&
            cfg_.objective != ForeForestConfig::Objective::SquaredError) {
            throw std::invalid_argument("ForeForest: FWBoost currently supports SquaredError objective "
                                        "only");
        }
        if (cfg_.objective == ForeForestConfig::Objective::QuantileError && cfg_.mode != ForeForestConfig::Mode::GBDT) {
            throw std::invalid_argument("ForeForest: QuantileError requires GBDT mode");
        }
        if (cfg_.objective == ForeForestConfig::Objective::QuantileError && cfg_.num_classes > 2)
            throw std::invalid_argument("ForeForest: QuantileError requires scalar targets");
        if (!(cfg_.quantile_tau > 0.0 && cfg_.quantile_tau < 1.0))
            throw std::invalid_argument("ForeForest: quantile_tau must be in (0, 1)");
        if (cfg_.efb_enabled && cfg_.tree_cfg.split_mode != TreeConfig::SplitMode::Histogram) {
            throw std::invalid_argument("ForeForest: EFB currently supports histogram split mode only");
        }
        if (cfg_.efb_enabled && cfg_.tree_cfg.neural_leaf.enabled) {
            throw std::invalid_argument("ForeForest: EFB is not compatible with neural leaf mode");
        }
        if (cfg_.ordered_categorical_enabled && cfg_.categorical_features.empty()) {
            throw std::invalid_argument("ForeForest: ordered categorical encoding requires categorical_features");
        }
        if (cfg_.ordered_categorical_enabled && cfg_.tree_cfg.split_mode != TreeConfig::SplitMode::Histogram) {
            throw std::invalid_argument("ForeForest: ordered categorical encoding currently requires histogram splits");
        }
        if (cfg_.ordered_categorical_enabled && cfg_.tree_cfg.neural_leaf.enabled) {
            throw std::invalid_argument("ForeForest: ordered categorical encoding is incompatible with neural leaves");
        }
        if (cfg_.ordered_boosting_enabled && cfg_.mode != ForeForestConfig::Mode::GBDT) {
            throw std::invalid_argument("ForeForest: ordered boosting requires GBDT mode");
        }
    }

    static inline bool efb_nonzero_(double v) {
        return std::isfinite(v) && std::abs(v) > 1e-15;
    }

    int efb_output_dim_() const {
        return (int)efb_passthrough_features_.size() + (int)efb_bundles_.size();
    }

    void reset_efb_state_() {
        efb_active_ = false;
        efb_input_dim_ = 0;
        efb_passthrough_features_.clear();
        efb_bundles_.clear();
        efb_bundle_offsets_.clear();
    }

    void maybe_build_efb_plan_(const double* X, int N, int P) {
        if (!cfg_.efb_enabled || !X || N <= 0 || P <= 0)
            return;

        struct Candidate {
            int feature = -1;
            std::vector<int> active_rows;
            double max_val = 0.0;
        };

        std::vector<Candidate> candidates;
        candidates.reserve((size_t)P);

        for (int j = 0; j < P; ++j) {
            std::vector<int> active;
            active.reserve((size_t)std::max(1, N / 16));

            bool has_nan = false;
            double f_max = -std::numeric_limits<double>::infinity();
            for (int i = 0; i < N; ++i) {
                const double v = X[(size_t)i * (size_t)P + (size_t)j];
                if (std::isnan(v)) {
                    has_nan = true;
                    break;
                }
                if (efb_nonzero_(v)) {
                    active.push_back(i);
                    if (v > f_max)
                        f_max = v;
                }
            }
            if (has_nan)
                continue;

            const int nnz = (int)active.size();
            if (nnz < cfg_.efb_min_nonzero)
                continue;

            const double density = (double)nnz / (double)N;
            if (density > cfg_.efb_sparse_threshold)
                continue;

            candidates.push_back(Candidate{j, std::move(active), f_max});
        }

        if (candidates.size() < 2)
            return;

        std::sort(candidates.begin(), candidates.end(),
                  [](const Candidate& a, const Candidate& b) { return a.active_rows.size() > b.active_rows.size(); });

        struct BundleState {
            std::vector<int> features;
            std::vector<uint8_t> occupied;
            std::vector<double> offsets;
            double current_offset = 0.0;
        };

        std::vector<BundleState> bundles;
        bundles.reserve(candidates.size() / 2 + 1);

        const int max_allowed_conflicts = (int)std::floor(cfg_.efb_max_conflict_rate * N);

        for (const auto& cand : candidates) {
            int placed = -1;
            for (int b = 0; b < (int)bundles.size(); ++b) {
                int conflicts = 0;
                for (int r : cand.active_rows) {
                    if (bundles[(size_t)b].occupied[(size_t)r]) {
                        conflicts++;
                        if (conflicts > max_allowed_conflicts)
                            break;
                    }
                }
                if (conflicts <= max_allowed_conflicts) {
                    placed = b;
                    break;
                }
            }

            if (placed < 0) {
                BundleState st;
                st.occupied.assign((size_t)N, (uint8_t)0);
                bundles.push_back(std::move(st));
                placed = (int)bundles.size() - 1;
            }

            auto& dst = bundles[(size_t)placed];
            dst.features.push_back(cand.feature);
            dst.offsets.push_back(dst.current_offset);

            // Advance the offset by the max value of this feature
            // (add a small epsilon to strictly separate feature value spaces)
            double shift_amount = std::max(0.0, cand.max_val);
            dst.current_offset += shift_amount + 1e-4;

            for (int r : cand.active_rows)
                dst.occupied[(size_t)r] = (uint8_t)1;
        }

        std::vector<uint8_t> is_bundled((size_t)P, (uint8_t)0);
        efb_bundles_.clear();
        efb_bundle_offsets_.clear();

        for (auto& b : bundles) {
            if (b.features.size() < 2)
                continue;
            efb_bundles_.push_back(std::move(b.features));
            efb_bundle_offsets_.push_back(std::move(b.offsets));
            for (int f : efb_bundles_.back())
                is_bundled[(size_t)f] = (uint8_t)1;
        }

        if (efb_bundles_.empty())
            return;

        efb_passthrough_features_.clear();
        efb_passthrough_features_.reserve((size_t)P);
        for (int j = 0; j < P; ++j) {
            if (!is_bundled[(size_t)j])
                efb_passthrough_features_.push_back(j);
        }

        efb_active_ = true;
    }

    std::vector<double> transform_with_efb_(const double* X, int N, int P) const {
        if (!efb_active_) {
            return std::vector<double>(X, X + (size_t)N * (size_t)P);
        }
        if (P != efb_input_dim_)
            throw std::invalid_argument("ForeForest: EFB transform P mismatch");

        const int Pout = efb_output_dim_();
        std::vector<double> Xt((size_t)N * (size_t)Pout, 0.0);

        for (int outj = 0; outj < (int)efb_passthrough_features_.size(); ++outj) {
            const int srcj = efb_passthrough_features_[(size_t)outj];
            for (int i = 0; i < N; ++i) {
                Xt[(size_t)i * (size_t)Pout + (size_t)outj] = X[(size_t)i * (size_t)P + (size_t)srcj];
            }
        }

        const int bundle_col0 = (int)efb_passthrough_features_.size();
        for (int b = 0; b < (int)efb_bundles_.size(); ++b) {
            const int outj = bundle_col0 + b;
            for (size_t fi = 0; fi < efb_bundles_[(size_t)b].size(); ++fi) {
                const int srcj = efb_bundles_[(size_t)b][fi];
                const double offset = efb_bundle_offsets_[(size_t)b][fi];

                for (int i = 0; i < N; ++i) {
                    const double v = X[(size_t)i * (size_t)P + (size_t)srcj];
                    // Only apply offset if the feature is active for this row
                    if (std::isnan(v) || !efb_nonzero_(v))
                        continue;

                    // Note: If there is a "conflict" (two bundled features
                    // active simultaneously), this simply sums them. The
                    // offsets ensure that their value spaces are disjoint, but
                    // the sum of two disjoint spaces might land in a weird
                    // intermediate bin. A small conflict rate (e.g. 0.01%)
                    // means this noise is mostly ignored during tree
                    // construction.
                    Xt[(size_t)i * (size_t)Pout + (size_t)outj] += (v + offset);
                }
            }
        }

        return Xt;
    }

    std::vector<double> transform_input_(const double* X, int N, int P) const {
        if (P != original_P_)
            throw std::invalid_argument("ForeForest: input feature count mismatch");
        std::vector<double> ordered;
        const double* current = X;
        int current_features = P;
        if (ordered_categorical_active_) {
            ordered = ordered_categorical_encoder_.transform(X, N, P);
            current = ordered.data();
            current_features = ordered_categorical_encoder_.output_feature_count();
        }
        if (efb_active_)
            return transform_with_efb_(current, N, current_features);
        return std::vector<double>(current, current + static_cast<size_t>(N) * static_cast<size_t>(current_features));
    }

    static inline double sigmoid_(double x) {
        if (x >= 0.0) {
            const double z = std::exp(-x);
            return 1.0 / (1.0 + z);
        }
        const double z = std::exp(x);
        return z / (1.0 + z);
    }

    bool uses_logloss_derivatives_() const {
        return cfg_.objective == ForeForestConfig::Objective::BinaryLogloss ||
               (cfg_.objective == ForeForestConfig::Objective::BinaryFocalLoss && cfg_.focal_gamma == 0.0);
    }

    struct FocalTerms {
        double sign, p, q, log_p, modulation;
    };

    static FocalTerms focal_terms_(double margin, double label, double gamma) {
        const double sign = 2.0 * label - 1.0;
        const double t = sign * margin;
        const double e = std::exp(-std::abs(t));
        const double small = e / (1.0 + e);
        const double large = 1.0 / (1.0 + e);
        const double q = t >= 0.0 ? small : large;
        return {sign, t >= 0.0 ? large : small, q, std::min(t, 0.0) - std::log1p(e), std::pow(q, gamma)};
    }

    // Compute per-sample weights based on class_weight setting
    std::vector<double> compute_sample_weights_(const double* y, int n) const {
        const bool binary = cfg_.num_classes <= 2;
        const int classes = binary ? 2 : cfg_.num_classes;
        const bool automatic = cfg_.class_weight != ClassWeight::None;
        if (!automatic && cfg_.custom_class_weights.empty() && (!binary || cfg_.scale_pos_weight == 1.0))
            return {};

        std::vector<double> per_class(classes, 1.0);
        auto class_index = [&](double label) {
            return binary ? static_cast<int>(label >= 0.5) : static_cast<int>(label);
        };
        if (automatic) {
            std::vector<int> counts(classes, 0);
            for (int i = 0; i < n; ++i)
                ++counts[class_index(y[i])];
            if (!binary || (counts[0] && counts[1])) {
                for (int c = 0; c < classes; ++c)
                    if (counts[c])
                        per_class[c] = static_cast<double>(n) / (static_cast<double>(classes) * counts[c]);
            }
        } else {
            if (!cfg_.custom_class_weights.empty())
                per_class = cfg_.custom_class_weights;
            if (binary)
                per_class[1] *= cfg_.scale_pos_weight;
        }
        std::vector<double> w(n);
        for (int i = 0; i < n; ++i)
            w[i] = per_class[class_index(y[i])];
        return w;
    }

    // Smallest value whose cumulative weight reaches tau (an empirical
    // pinball-loss minimizer). Equal weights need only a selection pass.
    double empirical_quantile_(std::vector<std::pair<double, double>>& samples) const {
        if (samples.empty())
            return 0.0;
        const double weight = samples.front().second;
        if (std::all_of(samples.begin(), samples.end(), [weight](auto s) { return s.second == weight; })) {
            const size_t rank = static_cast<size_t>(std::ceil(cfg_.quantile_tau * samples.size())) - 1;
            auto selected = samples.begin() + rank;
            std::nth_element(samples.begin(), selected, samples.end());
            return selected->first;
        }
        std::sort(samples.begin(), samples.end());
        double total = 0.0;
        for (const auto& sample : samples)
            total += sample.second;
        const double target = cfg_.quantile_tau * total;
        double cumulative = 0.0;
        for (const auto& [value, mass] : samples) {
            cumulative += mass;
            if (cumulative >= target)
                return value;
        }
        return samples.back().first;
    }

    double compute_base_score_(const double* y, int n) const {
        // The reference class has margin zero. Equal starting margins give
        // every class the same initial probability, regardless of label ID.
        if (cfg_.mode == ForeForestConfig::Mode::GBDT && cfg_.num_classes > 2)
            return 0.0;
        if (cfg_.objective == ForeForestConfig::Objective::QuantileError) {
            const auto weights = compute_sample_weights_(y, n);
            std::vector<std::pair<double, double>> samples;
            samples.reserve(n);
            for (int i = 0; i < n; ++i) {
                const double weight = weights.empty() ? 1.0 : weights[i];
                if (!std::isfinite(y[i]) || !std::isfinite(weight) || weight < 0.0)
                    throw std::invalid_argument("Quantile regression requires finite targets and nonnegative finite weights");
                if (weight > 0.0)
                    samples.emplace_back(y[i], weight);
            }
            return empirical_quantile_(samples);
        }
        if (cfg_.objective == ForeForestConfig::Objective::BinaryLogloss ||
            cfg_.objective == ForeForestConfig::Objective::BinaryFocalLoss) {
            double p = std::accumulate(y, y + n, 0.0) / std::max(1, n);
            p = std::clamp(p, 1e-12, 1.0 - 1e-12);
            return std::log(p / (1.0 - p));
        }
        if (cfg_.objective == ForeForestConfig::Objective::HuberError) {
            // A simple approximation for Huber base score is the median. We'll
            // use mean for simplicity unless we want to sort.
            return std::accumulate(y, y + n, 0.0) / std::max(1, n);
        }
        return std::accumulate(y, y + n, 0.0) / std::max(1, n);
    }

    void compute_grad_hess_(const double* y, int n, const std::vector<double>& F_ref, std::vector<double>& g,
                            std::vector<double>& h, std::span<const double> sw) const {
        if ((int)F_ref.size() != n)
            throw std::invalid_argument("ForeForest: F_ref size mismatch");
        if ((int)g.size() != n || (int)h.size() != n)
            throw std::invalid_argument("ForeForest: gradient/hessian buffer size mismatch");

        const bool needs_weight = !sw.empty();
        if (uses_logloss_derivatives_()) {
            execx::bulk_iota(ctx_, n, [&](int i) {
                const double p = sigmoid_(F_ref[i]);
                double gw = p - y[i];
                double hw = std::max(1e-12, p * (1.0 - p));
                if (needs_weight) {
                    gw *= sw[static_cast<size_t>(i)];
                    hw *= sw[static_cast<size_t>(i)];
                }
                g[static_cast<size_t>(i)] = gw;
                h[static_cast<size_t>(i)] = hw;
            });
            return;
        }

        if (cfg_.objective == ForeForestConfig::Objective::BinaryFocalLoss) {
            const double gamma = cfg_.focal_gamma;
            execx::bulk_iota(ctx_, n, [&](int i) {
                const auto [sign, p, q, log_p, mod] = focal_terms_(F_ref[i], y[i], gamma);
                double gw = sign * mod * (gamma * p * log_p - q);
                // Focal loss can have negative curvature on hard examples.
                // Tree split scoring requires a positive Hessian.
                const double curvature = mod * p * ((1.0 + 2.0 * gamma) * q + gamma * (q - gamma * p) * log_p);
                double hw = std::max(1e-5, curvature);
                if (needs_weight) {
                    gw *= sw[static_cast<size_t>(i)];
                    hw *= sw[static_cast<size_t>(i)];
                }
                g[static_cast<size_t>(i)] = gw;
                h[static_cast<size_t>(i)] = hw;
            });
            return;
        }

        if (cfg_.objective == ForeForestConfig::Objective::HuberError) {
            const double delta = cfg_.huber_delta;
            execx::bulk_iota(ctx_, n, [&](int i) {
                const double d = F_ref[i] - y[i];
                double gw, hw;
                if (std::abs(d) <= delta) {
                    gw = d;
                    hw = 1.0;
                } else {
                    gw = delta * (d > 0 ? 1.0 : -1.0);
                    hw = 1e-4;
                }
                if (needs_weight) {
                    gw *= sw[static_cast<size_t>(i)];
                    hw *= sw[static_cast<size_t>(i)];
                }
                g[static_cast<size_t>(i)] = gw;
                h[static_cast<size_t>(i)] = hw;
            });
            return;
        }

        if (cfg_.objective == ForeForestConfig::Objective::QuantileError) {
            const double tau = cfg_.quantile_tau;
            execx::bulk_iota(ctx_, n, [&](int i) {
                const double d = y[i] - F_ref[i];
                double gw = (d > 0.0) ? -tau : (1.0 - tau);
                double hw = 1.0; // surrogate curvature for split scoring
                if (needs_weight) {
                    gw *= sw[static_cast<size_t>(i)];
                    hw *= sw[static_cast<size_t>(i)];
                }
                g[static_cast<size_t>(i)] = gw;
                h[static_cast<size_t>(i)] = hw;
            });
            return;
        }

        execx::bulk_iota(ctx_, n, [&](int i) {
            double gw = F_ref[i] - y[i];
            double hw = 1.0;
            if (needs_weight) {
                gw *= sw[static_cast<size_t>(i)];
                hw *= sw[static_cast<size_t>(i)];
            }
            g[static_cast<size_t>(i)] = gw;
            h[static_cast<size_t>(i)] = hw;
        });
    }

    void compute_grad_hess_(const double* y, int n, double scalar_F, std::vector<double>& g,
                            std::vector<double>& h) const {
        std::vector<double> F((size_t)n, scalar_F);
        compute_grad_hess_(y, n, F, g, h, compute_sample_weights_(y, n));
    }

    void compute_grad_hess_multiclass_(const double* labels, const std::vector<double>& margins, int class_index,
                                       std::span<const double> weights, std::vector<double>& mass, std::vector<double>& g,
                                       std::vector<double>& h) const {
        const int outputs = cfg_.num_classes - 1;
        executor_->parallel_for(0, N_, 1024, [&](int begin, int end) {
            for (int i = begin; i < end; ++i) {
                const auto row = std::span(margins).subspan(static_cast<size_t>(i) * outputs, outputs);
                const double p = multiclass::take_class_probability(row, class_index, mass[i]);
                const double weight = weights.empty() ? 1.0 : weights[i];
                g[i] = weight * (p - (labels[i] == class_index));
                h[i] = weight * std::max(1e-12, p * (1.0 - p));
            }
        });
    }

    TreeConfig make_tree_cfg_() const {
        TreeConfig tc = cfg_.tree_cfg;
        tc.colsample_bytree_percent = std::clamp((int)std::round(100.0 * cfg_.colsample_bytree), 1, 100);
        tc.colsample_bynode_percent = std::clamp((int)std::round(100.0 * cfg_.colsample_bynode), 1, 100);
        if (tc.goss.enabled && !tc.goss.scale_hessian) {
            tc.goss.scale_hessian = true;
        }
        return tc;
    }

    // All scalar trees in a fit use the same bin layout. Keep the bounded
    // free list alive only until the training loop finishes.
    std::shared_ptr<HistogramPool> make_histogram_pool_() const {
        if (!cfg_.tree_cfg.cache_histograms || cfg_.tree_cfg.max_histogram_pool_size <= 0)
            return {};
        const size_t bins = ghs_->tree_bins()->offsets.back();
        return std::make_shared<HistogramPool>(bins, 1, cfg_.tree_cfg.max_histogram_pool_size);
    }

    UnifiedTree build_tree_(const std::vector<double>& g, const std::vector<double>& h, const std::vector<int>& rows,
                            uint64_t tree_seed, const std::shared_ptr<HistogramPool>& pool,
                            const UnifiedTree::LeafEstimator& estimate_leaf = {}) {
#ifdef FORETREE_HAS_CUDA
        std::unique_lock<std::mutex> cuda_lock(cuda_training_mutex_, std::defer_lock);
        if (cuda_histogram_engine_)
            cuda_lock.lock();
#endif
        TreeConfig tc = make_tree_cfg_();
        tc.rng_seed = tree_seed;

        UnifiedTree T(tc, ghs_.get(), executor_, pool);

        // Set matrices: exact splits use Xraw_exact_, neural leaves use
        // Xraw_neural_
        if (Xraw_exact_) {
            T.set_raw_matrix(Xraw_exact_, Xmiss_exact_);
        }
        T.set_raw_for_neural(Xraw_neural_, Xmiss_neural_);
        T.set_neural_leaf_config(cfg_.neural_cfg);
        const bool quantized = cfg_.quantized_gradients && cfg_.mode != ForeForestConfig::Mode::Bagging &&
                               tc.split_mode == TreeConfig::SplitMode::Histogram && !tc.neural_leaf.enabled;
#ifdef FORETREE_HAS_CUDA
        if (cuda_histogram_engine_ && tc.split_mode == TreeConfig::SplitMode::Histogram &&
            !tc.neural_leaf.enabled) {
            std::vector<float> gradients(g.begin(), g.end());
            std::vector<float> hessians(h.begin(), h.end());
            cuda_histogram_engine_->set_gradients(gradients, hessians);
            T.set_cuda_histogram_engine(cuda_histogram_engine_.get());
        }
#endif

        // Boosting modes only: bagging may build trees concurrently (they would
        // share the packed buffer) and its gradients are constant anyway.
        if (quantized) {
            T.set_quantized_gradients(quantize_gradients_(g, h, tree_seed));
        }

        T.fit_with_row_ids(*compact_codes_, g, h, rows, estimate_leaf);
        return T;
    }

    // Stochastic rounding of g (signed) and h (non-negative) to integer
    // levels, packed for QuantizedFeatureMajorHistogramKernel. Unbiased:
    // E[level * scale] equals the exact value. Deterministic for a seed.
    QuantizedGradients quantize_gradients_(const std::vector<double>& g, const std::vector<double>& h,
                                           uint64_t seed) {
        const int bits = std::clamp(cfg_.quantized_gradient_bits, 2, 8);
        const int g_levels = (1 << (bits - 1)) - 1;
        const int h_levels = (1 << bits) - 1;
        double g_max = 0.0, h_max = 0.0;
        for (size_t i = 0; i < g.size(); ++i) {
            g_max = std::max(g_max, std::abs(g[i]));
            h_max = std::max(h_max, h[i]);
        }
        QuantizedGradients q;
        q.g_scale = g_max > 0.0 ? g_max / g_levels : 1.0;
        q.h_scale = h_max > 0.0 ? h_max / h_levels : 1.0;
        gradients_quantized_.resize(g.size());
        const double g_inv = 1.0 / q.g_scale, h_inv = 1.0 / q.h_scale;
        auto uniform = [seed](uint64_t i, uint64_t stream) {
            uint64_t x = seed ^ (i * 0x9E3779B97F4A7C15ULL) ^ (stream << 62);
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            x ^= x >> 31;
            return static_cast<double>(x >> 11) * 0x1.0p-53;
        };
        executor_->parallel_for(0, static_cast<int>(g.size()), 16384, [&](int begin, int end) {
            for (int i = begin; i < end; ++i) {
                const auto idx = static_cast<uint64_t>(i);
                const int gl = std::clamp(static_cast<int>(std::floor(g[static_cast<size_t>(i)] * g_inv + uniform(idx, 0))),
                                          -g_levels, g_levels);
                const int hl = std::clamp(static_cast<int>(std::floor(h[static_cast<size_t>(i)] * h_inv + uniform(idx, 1))),
                                          0, h_levels);
                gradients_quantized_[static_cast<size_t>(i)] = pack_quantized(gl, hl);
            }
        });
        q.packed = gradients_quantized_.data();
        return q;
    }

    // ===================== Bagging ===========================
    int bagging_outputs_() const {
        return cfg_.mode == ForeForestConfig::Mode::Bagging && cfg_.num_classes > 2 ? cfg_.num_classes : 1;
    }

    uint64_t bag_seed_(int round) const {
        return cfg_.rng_seed + 0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(round) + 1);
    }

    std::vector<int> sample_bag_(int round) const {
        std::mt19937_64 rng(bag_seed_(round));
        const int k = std::max(1, static_cast<int>(std::round(cfg_.rf_row_subsample * N_)));
        std::vector<int> rows(cfg_.rf_bootstrap ? k : N_);
        if (cfg_.rf_bootstrap) {
            std::uniform_int_distribution<int> draw(0, N_ - 1);
            for (int& row : rows) row = draw(rng);
            if (cfg_.rf_bootstrap_dedup) {
                std::sort(rows.begin(), rows.end());
                rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
            }
        } else {
            std::iota(rows.begin(), rows.end(), 0);
            std::shuffle(rows.begin(), rows.end(), rng);
            rows.resize(k);
        }
        return rows;
    }

    void train_bagging_(std::vector<double>& g, std::vector<double>& h, const double* y) {
        const int outputs = bagging_outputs_();
        const int rounds = cfg_.n_estimators;
        const auto pool = make_histogram_pool_();
        trees_.resize(rounds * outputs);
        tree_weights_.assign(trees_.size(), 1.0);
        // Reuse the same bootstrap sample across one-vs-rest targets. Process
        // classes sequentially so gradient storage stays linear in row count.
        if (outputs > 1) {
            auto weights = compute_sample_weights_(y, N_);
            if (!weights.empty()) h = std::move(weights);
        }
        for (int c = 0; c < outputs; ++c) {
            for (int i = 0; i < N_; ++i)
                g[i] = outputs == 1 ? -y[i] : (y[i] == c ? -h[i] : 0.0);
            UnifiedTree::LeafEstimator estimate;
            if (outputs > 1) {
                estimate = [&](std::span<const int> rows) {
                    double positive = 0, total = 0;
                    for (int i : rows) {
                        positive -= g[i];
                        total += h[i];
                    }
                    return total > 0 ? positive / total : 0.0;
                };
            }
            auto build_one = [&](int round) {
                auto& tree = trees_[round * outputs + c];
                tree = build_tree_(g, h, sample_bag_(round), bag_seed_(round), pool, estimate);
                tree.finalize_forest_tree_();
            };
            if (cfg_.rf_parallel)
                execx::bulk_iota(ctx_, rounds, build_one);
            else
                for (int t = 0; t < rounds; ++t) build_one(t);
        }
    }

    // Convert averaged class estimates to the same reference logits as GBDT.
    static void bag_margins_(std::vector<double>& values, int outputs) {
        if (outputs == 1) return;
        size_t dst = 0;
        for (size_t i = 0; i < values.size(); i += outputs) {
            const double ref = std::max(values[i + outputs - 1], 1e-12);
            for (int c = 0; c < outputs - 1; ++c)
                values[dst++] = std::log(std::max(values[i + c], 1e-12) / ref);
        }
        values.resize(dst);
    }

    void compute_oob_(const double* y, const double* raw) {
        const int outputs = bagging_outputs_();
        oob_counts_.assign(N_, 0);
        std::vector<double> sums(static_cast<size_t>(N_) * outputs, 0.0);
        // Replay samples in model order for deterministic accumulation without
        // retaining an estimators-by-rows membership matrix.
        std::vector<int> last_seen(N_, -1);
        for (int t = 0; t < cfg_.n_estimators; ++t) {
            for (int row : sample_bag_(t)) last_seen[row] = t;
            for (int i = 0; i < N_; ++i) {
                if (last_seen[i] == t) continue;
                ++oob_counts_[i];
                for (int c = 0; c < outputs; ++c)
                    sums[static_cast<size_t>(i) * outputs + c] +=
                        trees_[t * outputs + c].predict_one_binned(*compact_codes_, i, raw);
            }
        }
        for (int i = 0; i < N_; ++i)
            for (int c = 0; c < outputs; ++c)
                sums[static_cast<size_t>(i) * outputs + c] /= std::max(1, oob_counts_[i]);
        bag_margins_(sums, outputs);
        oob_predictions_ = finalize_prediction_(std::move(sums), true);
        int covered = 0;
        double mean = 0, variance = 0, error = 0;
        for (int i = 0; i < N_; ++i) {
            auto row = std::span(oob_predictions_).subspan(static_cast<size_t>(i) * outputs, outputs);
            if (!oob_counts_[i]) {
                std::fill(row.begin(), row.end(), std::numeric_limits<double>::quiet_NaN());
                continue;
            }
            ++covered;
            if (outputs > 1) {
                error += (std::max_element(row.begin(), row.end()) - row.begin() != static_cast<int>(y[i]));
            } else {
                const double delta = y[i] - mean;
                mean += delta / covered;
                variance += delta * (y[i] - mean);
                error += (row[0] - y[i]) * (row[0] - y[i]);
            }
        }
        if (outputs > 1 && covered) oob_score_ = 1.0 - error / covered;
        if (outputs == 1 && covered > 1)
            oob_score_ = variance > 0 ? 1.0 - error / variance : (error == 0 ? 1.0 : 0.0);
    }

    // ===================== Boosting with DART ===========================
#ifdef FORETREE_HAS_CUDA
    // Whole-tree GPU training covers GBDT with squared error, logloss or
    // multiclass softmax, leaf-wise growth, plain axis histogram splits, and
    // row / column subsampling. Anything else trains on the CPU path.
    // Rows at which Device::Auto starts preferring the GPU trainer (below this
    // the CPU is as fast; measured 15k x 8: tie, 30k x 16: GPU 0.34s vs 0.44s).
    static constexpr int kAutoGpuMinRows = 20000;
    static constexpr double kAutoGpuMinCells = 250000.0;

    bool gpu_training_supported_() const {
        if (gpu_training_blocker_() != nullptr || !compact_codes_)
            return false;
        if (cfg_.device == ForeForestConfig::Device::CUDA)
            return true;
        if (cfg_.device == ForeForestConfig::Device::Auto)
            return compact_codes_->rows() >= kAutoGpuMinRows &&
                   static_cast<double>(compact_codes_->rows()) * compact_codes_->features() >= kAutoGpuMinCells;
        return false;
    }

    void train_gbdt_gpu_(const double* y, const QuantizedDataset* Xb_valid, int N_valid, const double* y_valid,
                         const double* Xraw_valid) {
        const TreeConfig tc = make_tree_cfg_();
        // Multiclass: K explicit class margins (the last class is implicit),
        // one tree per class and round, as on the CPU.
        const int K = std::max(cfg_.num_classes - 1, 1);
        const bool multiclass = cfg_.num_classes > 2;
        std::vector<double> weights = compute_sample_weights_(y, N_);
        if (std::all_of(weights.begin(), weights.end(), [](double w) { return w == 1.0; }))
            weights.clear();
        const auto objective = multiclass ? cuda::GpuObjective::Multiclass
                               : cfg_.objective == ForeForestConfig::Objective::BinaryLogloss
                                   ? cuda::GpuObjective::BinaryLogloss
                                   : cuda::GpuObjective::SquaredError;
        cuda::GpuTreeTrainer trainer(*compact_codes_, std::span<const double>(y, static_cast<size_t>(N_)),
                                     weights, objective, base_score_, K);
        cuda::GpuTreeParams params;
        params.max_leaves = tc.max_leaves;
        params.max_depth = tc.max_depth;
        params.min_samples_leaf = tc.min_samples_leaf;
        params.min_child_weight = tc.min_child_weight;
        params.lambda = tc.lambda_;
        params.alpha = tc.alpha_;
        params.gamma = tc.gamma_;
        params.missing_policy = tc.missing_policy == TreeConfig::MissingPolicy::AlwaysLeft    ? 1
                                : tc.missing_policy == TreeConfig::MissingPolicy::AlwaysRight ? 2
                                                                                               : 0;
        params.tree_feature_percent = tc.colsample_bytree_percent;
        params.node_feature_percent = tc.colsample_bynode_percent;
        params.feature_bagging_k = tc.feature_bagging_k;
        params.feature_bagging_with_replacement = tc.feature_bagging_with_replacement;

        const bool has_valid = (Xb_valid && y_valid && N_valid > 0);
        std::vector<double> F_valid, pred_valid_buffer;
        if (has_valid) {
            F_valid.assign(static_cast<size_t>(N_valid) * static_cast<size_t>(K), base_score_);
            pred_valid_buffer.resize(static_cast<size_t>(N_valid));
        }
        int rounds_without_improve = 0;
        std::vector<UnifiedTree::AxisNodeSpec> spec;
        std::vector<double> values;
        const int rounds = multiclass ? cfg_.n_estimators / K : cfg_.n_estimators;
        for (int m = 0; m < rounds; ++m) {
            for (int c = 0; c < K; ++c) {
                const std::vector<int> rows = sample_rows_for_gbdt_(m, rounds);
                params.seed = cfg_.rng_seed + 0x9E3779B97F4A7C15ULL * static_cast<uint64_t>(m * K + c + 1);
                const std::vector<cuda::GpuTreeNode> nodes =
                    rows.size() == static_cast<size_t>(N_) ? trainer.grow(params, c)
                                                           : trainer.grow(params, c, rows);
                spec.assign(nodes.size(), {});
                for (size_t i = 0; i < nodes.size(); ++i) {
                    const auto& n = nodes[i];
                    spec[i] = {n.feature, n.threshold, n.missing_left, n.left, n.right, n.is_leaf,
                               n.depth,   n.count,     n.G,            n.H,    n.gain};
                }
                UnifiedTree T(tc, ghs_.get(), executor_);
                T.adopt_axis_tree(P_, spec);
                values.assign(nodes.size(), 0.0);
                for (size_t i = 0; i < nodes.size(); ++i)
                    values[i] = T.node_leaf_value(static_cast<int>(i));
                const double wt_new = cfg_.learning_rate;
                trainer.update_margins(nodes, values, wt_new, c);
                T.finalize_forest_tree_();
                trees_.push_back(std::move(T));
                tree_weights_.push_back(wt_new);

                if (has_valid) {
                    predict_tree_on_binned_(trees_.back(), *Xb_valid, N_valid, P_, Xraw_valid, pred_valid_buffer);
                    for (int i = 0; i < N_valid; ++i)
                        F_valid[static_cast<size_t>(i) * static_cast<size_t>(K) + static_cast<size_t>(c)] +=
                            wt_new * pred_valid_buffer[static_cast<size_t>(i)];
                }
            }

            if (cfg_.track_train_metric) {
                const std::vector<double> F = trainer.margins();
                train_metric_history_.push_back(compute_metric_from_margin_(F, y, N_));
            }
            if (has_valid) {
                const double valid_metric = compute_metric_from_margin_(F_valid, y_valid, N_valid);
                valid_metric_history_.push_back(valid_metric);
                if (valid_metric + cfg_.early_stopping_min_delta < best_score_) {
                    best_score_ = valid_metric;
                    best_iteration_ = static_cast<int>(trees_.size());
                    rounds_without_improve = 0;
                } else if (cfg_.early_stopping_enabled && ++rounds_without_improve >= cfg_.early_stopping_rounds) {
                    early_stopped_ = true;
                    break;
                }
            } else {
                best_iteration_ = static_cast<int>(trees_.size());
            }
        }
        finalize_best_iteration_(has_valid);
    }
#endif

    // First reason whole-tree GPU training cannot run for this configuration,
    // or nullptr when it can (GBDT with squared error / logloss / multiclass,
    // leaf-wise, plain axis histogram splits, forest row subsampling and column
    // subsampling, no constraints).
    const char* gpu_training_blocker_() const {
#ifndef FORETREE_HAS_CUDA
        return "built without CUDA";
#else
        if (!cuda::is_available())
            return "no CUDA device";
        const TreeConfig& t = cfg_.tree_cfg;
        if (cfg_.mode != ForeForestConfig::Mode::GBDT)
            return "mode is not GBDT";
        if (cfg_.objective != ForeForestConfig::Objective::SquaredError &&
            cfg_.objective != ForeForestConfig::Objective::BinaryLogloss)
            return "objective is not squared error or binary logloss";
        if (cfg_.dart_enabled)
            return "DART";
        if (t.goss.enabled)
            return "GOSS";
        // Forest-level row subsampling and tree/node column subsampling run on
        // the GPU; the tree-level row samplers do not.
        if (t.subsample_bytree < 1.0 || t.subsample_bylevel < 1.0 || t.subsample_bynode < 1.0)
            return "tree-level row subsampling";
        if (t.split_mode != TreeConfig::SplitMode::Histogram)
            return "exact / hybrid split mode";
        if (t.growth != TreeConfig::Growth::LeafWise)
            return "level-wise / oblivious growth";
        if (t.enable_categorical_splits)
            return "categorical splits";
        if (t.enable_oblique_splits)
            return "oblique splits";
        if (t.enable_pair_interaction_splits)
            return "pair-interaction splits";
        if (!t.monotone_constraints.empty())
            return "monotone constraints";
        if (!t.interaction_constraints.empty())
            return "interaction constraints";
        if (t.neural_leaf.enabled)
            return "neural leaves";
        if (t.sgld_enabled)
            return "SGLD";
        if (t.on_tree.enabled)
            return "on-tree pruning";
        if (t.leaf_depth_penalty != 0.0)
            return "leaf depth penalty";
        if (cfg_.ordered_boosting_enabled)
            return "ordered boosting";
        if (cfg_.hist_cfg.max_bins > 1023)
            return "max_bins > 1023";
        return nullptr;
#endif
    }

    void finalize_best_iteration_(bool has_valid) {
        if (has_valid && best_iteration_ == 0 && !valid_metric_history_.empty()) {
            best_iteration_ = static_cast<int>(trees_.size());
            best_score_ = valid_metric_history_.back();
        }
        if (!has_valid || !cfg_.early_stopping_enabled || best_iteration_ <= 0 ||
            best_iteration_ >= static_cast<int>(trees_.size()))
            return;

        trees_.resize(static_cast<size_t>(best_iteration_));
        tree_weights_.resize(static_cast<size_t>(best_iteration_));
        if (static_cast<int>(train_metric_history_.size()) > best_iteration_)
            train_metric_history_.resize(static_cast<size_t>(best_iteration_));
        if (static_cast<int>(valid_metric_history_.size()) > best_iteration_)
            valid_metric_history_.resize(static_cast<size_t>(best_iteration_));
    }

    void train_gbdt_(std::vector<double>& g, std::vector<double>& h, const double* y) {
        train_gbdt_(g, h, y, nullptr, 0, nullptr, nullptr);
    }

    void train_gbdt_(std::vector<double>& g, std::vector<double>& h, const double* y, const QuantizedDataset* Xb_valid,
                     int N_valid, const double* y_valid, const double* Xraw_valid) {
        const int M = cfg_.n_estimators;
        int K_ = std::max(cfg_.num_classes - 1, 1);

#ifdef FORETREE_HAS_CUDA
        if (gpu_training_supported_()) {
            training_backend_ = "gpu";
            train_gbdt_gpu_(y, Xb_valid, N_valid, y_valid, Xraw_valid);
            return;
        }
#endif
        const auto pool = make_histogram_pool_();
        const auto weights = compute_sample_weights_(y, N_);
        if (K_ <= 1) {
            // Scalar path
            std::vector<double> F(N_, base_score_);
            std::vector<double> pred_buffer(N_);
            const bool has_valid = (Xb_valid && y_valid && N_valid > 0);
            std::vector<double> F_valid;
            std::vector<double> pred_valid_buffer;
            if (has_valid) {
                F_valid.assign((size_t)N_valid, base_score_);
                pred_valid_buffer.resize((size_t)N_valid);
            }
            int rounds_without_improve = 0;

            for (int m = 0; m < M; ++m) {
                std::vector<int> dropped = select_dropout_trees_();
                std::vector<double> Fbase = compute_base_prediction_(F, dropped, pred_buffer);

                const auto& F_ref = dropped.empty() ? F : Fbase;
                compute_grad_hess_(y, N_, F_ref, g, h, weights);

                std::vector<int> rows = sample_rows_for_gbdt_(m, M);
                uint64_t seed = cfg_.rng_seed + 0x9E3779B97F4A7C15ULL * (m + 1);
                UnifiedTree::LeafEstimator estimate_leaf;
                std::vector<std::pair<double, double>> residuals;
                if (cfg_.objective == ForeForestConfig::Objective::QuantileError) {
                    estimate_leaf = [&](std::span<const int> leaf_rows) {
                        residuals.clear();
                        for (int i : leaf_rows)
                            if (h[i] > 0.0)
                                residuals.emplace_back(y[i] - F_ref[i], h[i]);
                        return empirical_quantile_(residuals);
                    };
                }
                UnifiedTree T = build_tree_(g, h, rows, seed, pool, estimate_leaf);

                double wt_new = cfg_.learning_rate;
                if (cfg_.dart_enabled && cfg_.dart_normalize && !dropped.empty()) {
                    wt_new =
                        apply_dart_normalization_(dropped, F, pred_buffer, has_valid ? &F_valid : nullptr, Xb_valid,
                                                  N_valid, Xraw_valid, has_valid ? &pred_valid_buffer : nullptr);
                }

                trees_.push_back(std::move(T));
                tree_weights_.push_back(wt_new);

                train_tree_predictions_(trees_.back(), pred_buffer);
                for (int i = 0; i < N_; ++i) {
                    F[i] += wt_new * pred_buffer[i];
                }

                if (cfg_.track_train_metric)
                    train_metric_history_.push_back(compute_metric_from_margin_(F, y, N_));

                if (has_valid) {
                    predict_tree_on_binned_(trees_.back(), *Xb_valid, N_valid, P_, Xraw_valid, pred_valid_buffer);
                    for (int i = 0; i < N_valid; ++i) {
                        F_valid[(size_t)i] += wt_new * pred_valid_buffer[(size_t)i];
                    }

                    const double valid_metric = compute_metric_from_margin_(F_valid, y_valid, N_valid);
                    valid_metric_history_.push_back(valid_metric);

                    const bool improved = (valid_metric + cfg_.early_stopping_min_delta) < best_score_;
                    if (improved) {
                        best_score_ = valid_metric;
                        best_iteration_ = (int)trees_.size();
                        rounds_without_improve = 0;
                    } else if (cfg_.early_stopping_enabled) {
                        ++rounds_without_improve;
                        if (rounds_without_improve >= cfg_.early_stopping_rounds) {
                            early_stopped_ = true;
                            break;
                        }
                    }
                } else {
                    best_iteration_ = (int)trees_.size();
                }
            }
            finalize_best_iteration_(has_valid);
            return;
        }

        // Multiclass: K-1 trees per round
        int rounds = K_ > 1 ? M / K_ : M;
        std::vector<double> F_all(static_cast<size_t>(N_) * static_cast<size_t>(K_), base_score_);
        std::vector<double> pred_buffer(N_);
        std::vector<double> mass(N_);
        const bool has_valid = (Xb_valid && y_valid && N_valid > 0);
        std::vector<double> F_valid;
        std::vector<double> pred_valid_buffer;
        if (has_valid) {
            F_valid.assign((size_t)N_valid * static_cast<size_t>(K_), base_score_);
            pred_valid_buffer.resize(static_cast<size_t>(N_valid));
        }
        int rounds_without_improve = 0;

        for (int r = 0; r < rounds; ++r) {
            for (int c = 0; c < K_; ++c) {
                // Compute gradients for class c (one-vs-all)
                compute_grad_hess_multiclass_(y, F_all, c, weights, mass, g, h);

                std::vector<int> rows = sample_rows_for_gbdt_(r, rounds);
                uint64_t seed = cfg_.rng_seed + 0x9E3779B97F4A7C15ULL * ((r * K_ + c) + 1);

                // Build tree with K=1 (scalar output) but multiclass-aware
                // config
                TreeConfig tc = make_tree_cfg_();
                tc.num_classes = 1;
                tc.rng_seed = seed;
                UnifiedTree T(tc, ghs_.get(), executor_, pool);
                if (Xraw_exact_) {
                    T.set_raw_matrix(Xraw_exact_, Xmiss_exact_);
                }
                T.set_raw_for_neural(Xraw_neural_, Xmiss_neural_);
                T.set_neural_leaf_config(cfg_.neural_cfg);
                T.fit_with_row_ids(*compact_codes_, g, h, rows);

                trees_.push_back(std::move(T));
                tree_weights_.push_back(cfg_.learning_rate);

                // Update F for this class and release its row routing state.
                train_tree_predictions_(trees_.back(), pred_buffer);
                executor_->parallel_for(0, N_, 1024, [&](int begin, int end) {
                    for (int i = begin; i < end; ++i) {
                        double& margin = F_all[static_cast<size_t>(i) * K_ + c];
                        margin += cfg_.learning_rate * pred_buffer[i];
                        mass[i] += std::exp(margin);
                    }
                });
                if (has_valid) {
                    predict_tree_on_binned_(trees_.back(), *Xb_valid, N_valid, P_, Xraw_valid, pred_valid_buffer);
                    for (int i = 0; i < N_valid; ++i)
                        F_valid[static_cast<size_t>(i) * static_cast<size_t>(K_) + static_cast<size_t>(c)] +=
                            cfg_.learning_rate * pred_valid_buffer[static_cast<size_t>(i)];
                }
            }

            if (cfg_.track_train_metric)
                train_metric_history_.push_back(compute_metric_from_margin_(F_all, y, N_));

            if (has_valid) {
                const double valid_metric = compute_metric_from_margin_(F_valid, y_valid, N_valid);
                valid_metric_history_.push_back(valid_metric);
                if (valid_metric + cfg_.early_stopping_min_delta < best_score_) {
                    best_score_ = valid_metric;
                    best_iteration_ = (int)trees_.size();
                    rounds_without_improve = 0;
                } else if (cfg_.early_stopping_enabled) {
                    ++rounds_without_improve;
                    if (rounds_without_improve >= cfg_.early_stopping_rounds) {
                        early_stopped_ = true;
                        break;
                    }
                }
            } else {
                best_iteration_ = (int)trees_.size();
            }
        }

        finalize_best_iteration_(has_valid);
    }

    std::vector<int> select_dropout_trees_() {
        std::vector<int> dropped;
        if (!cfg_.dart_enabled || trees_.empty())
            return dropped;
        // Don't drop the only tree - gradients must reflect all existing trees
        if (cfg_.dart_one_drop_min && trees_.size() == 1) {
            return dropped;
        }
        // Never drop every tree; dart_max_drop <= 0 means no cap beyond that.
        const int max_drop = cfg_.dart_max_drop > 0 ? std::min(cfg_.dart_max_drop, (int)trees_.size() - 1)
                                                    : (int)trees_.size() - 1;

        std::uniform_real_distribution<double> U(0.0, 1.0);
        for (size_t t = 0; t < trees_.size(); ++t) {
            if (U(rng_) < cfg_.dart_drop_rate) {
                dropped.push_back((int)t);
            }
        }

        if ((int)dropped.size() > max_drop) {
            std::shuffle(dropped.begin(), dropped.end(), rng_);
            dropped.resize(static_cast<size_t>(std::max(0, max_drop)));
        }

        if (dropped.empty() && cfg_.dart_one_drop_min && max_drop > 0) {
            std::uniform_int_distribution<int> D(0, (int)trees_.size() - 1);
            dropped.push_back(D(rng_));
        }

        return dropped;
    }

    std::vector<double> compute_base_prediction_(const std::vector<double>& F, const std::vector<int>& dropped,
                                                 std::vector<double>& pred_buffer) const {
        if (dropped.empty())
            return {};

        std::vector<double> Fbase = F;
        for (int t : dropped) {
            predict_tree_on_binned_(trees_[t], *compact_codes_, N_, P_, Xraw_neural_, pred_buffer);
            const double wt = tree_weights_[t];
            execx::bulk_iota(ctx_, N_, [&](int i) { Fbase[i] -= wt * pred_buffer[i]; });
        }
        return Fbase;
    }

    std::vector<int> sample_rows_for_gbdt_(int iteration, int iterations) {
        std::vector<int> rows;
        if (cfg_.ordered_boosting_enabled) {
            const double progress =
                iterations <= 1 ? 1.0 : static_cast<double>(iteration) / static_cast<double>(iterations - 1);
            const double fraction =
                cfg_.ordered_boosting_min_prefix + (1.0 - cfg_.ordered_boosting_min_prefix) * progress;
            const int minimum_prefix = std::min(N_, std::max(1, cfg_.tree_cfg.min_samples_split));
            const int prefix = std::clamp(static_cast<int>(std::ceil(fraction * N_)), minimum_prefix, N_);
            rows.assign(ordered_boosting_order_.begin(), ordered_boosting_order_.begin() + prefix);
            if (!cfg_.gbdt_use_subsample || cfg_.gbdt_row_subsample >= 1.0)
                return rows;
            std::vector<int> sampled;
            sampled.reserve(rows.size());
            std::uniform_real_distribution<double> uniform(0.0, 1.0);
            for (int row : rows)
                if (uniform(rng_) < cfg_.gbdt_row_subsample)
                    sampled.push_back(row);
            if (sampled.empty())
                sampled.push_back(rows.front());
            return sampled;
        }
        if (cfg_.gbdt_use_subsample && cfg_.gbdt_row_subsample < 1.0) {
            std::uniform_real_distribution<double> U(0.0, 1.0);
            for (int i = 0; i < N_; ++i) {
                if (U(rng_) < cfg_.gbdt_row_subsample) {
                    rows.push_back(i);
                }
            }
            if (rows.empty()) {
                std::uniform_int_distribution<int> D(0, N_ - 1);
                rows.push_back(D(rng_));
            }
        } else {
            rows.resize(N_);
            std::iota(rows.begin(), rows.end(), 0);
        }
        return rows;
    }

    std::vector<int> sample_rows_for_fw_() {
        std::vector<int> rows;
        if (cfg_.fw_use_subsample && cfg_.fw_row_subsample < 1.0) {
            std::uniform_real_distribution<double> U(0.0, 1.0);
            for (int i = 0; i < N_; ++i) {
                if (U(rng_) < cfg_.fw_row_subsample) {
                    rows.push_back(i);
                }
            }
            if (rows.empty()) {
                std::uniform_int_distribution<int> D(0, N_ - 1);
                rows.push_back(D(rng_));
            }
        } else {
            rows.resize(N_);
            std::iota(rows.begin(), rows.end(), 0);
        }
        return rows;
    }

    double fw_line_search_alpha_(const std::vector<double>& F, const std::vector<double>& h_pred, const double* y,
                                 int n) const {
        if (!y || n <= 0 || (int)F.size() < n || (int)h_pred.size() < n)
            return 0.0;

        const int points = std::max(2, cfg_.fw_line_search_points);
        const double alpha_max = std::max(0.0, cfg_.fw_alpha_max);
        double best_a = 0.0;
        double best_obj = std::numeric_limits<double>::infinity();

        for (int k = 0; k < points; ++k) {
            const double a = (points <= 1) ? 0.0 : (alpha_max * (double)k / (double)(points - 1));
            double mse = 0.0;
            for (int i = 0; i < n; ++i) {
                const double d = (F[(size_t)i] + a * h_pred[(size_t)i]) - y[i];
                mse += d * d;
            }
            mse /= std::max(1, n);
            const double obj = mse + cfg_.fw_nu * std::abs(a);
            if (obj < best_obj) {
                best_obj = obj;
                best_a = a;
            }
        }
        return best_a;
    }

    void train_fwboost_(std::vector<double>& g, std::vector<double>& h, const double* y) {
        train_fwboost_(g, h, y, nullptr, 0, nullptr, nullptr);
    }

    void train_fwboost_(std::vector<double>& g, std::vector<double>& h, const double* y,
                        const QuantizedDataset* Xb_valid, int N_valid, const double* y_valid,
                        const double* Xraw_valid) {
        const auto pool = make_histogram_pool_();
        const auto weights = compute_sample_weights_(y, N_);
        const int M = cfg_.n_estimators;
        std::vector<double> F(N_, base_score_);
        std::vector<double> pred_buffer(N_);
        const bool has_valid = (Xb_valid && y_valid && N_valid > 0);
        std::vector<double> F_valid;
        std::vector<double> pred_valid_buffer;
        if (has_valid) {
            F_valid.assign((size_t)N_valid, base_score_);
            pred_valid_buffer.resize((size_t)N_valid);
        }
        int rounds_without_improve = 0;

        for (int m = 0; m < M; ++m) {
            compute_grad_hess_(y, N_, F, g, h, weights);

            std::vector<int> rows = sample_rows_for_fw_();
            uint64_t seed = cfg_.rng_seed + 0x9E3779B97F4A7C15ULL * (m + 1);
            UnifiedTree T = build_tree_(g, h, rows, seed, pool);

            train_tree_predictions_(T, pred_buffer);

            const double alpha = fw_line_search_alpha_(F, pred_buffer, y, N_);
            if (alpha <= cfg_.fw_alpha_tol) {
                early_stopped_ = true;
                break;
            }

            const double wt_new = cfg_.learning_rate * alpha;
            trees_.push_back(std::move(T));
            tree_weights_.push_back(wt_new);

            for (int i = 0; i < N_; ++i) {
                F[i] += wt_new * pred_buffer[(size_t)i];
            }

            if (cfg_.track_train_metric)
                train_metric_history_.push_back(compute_metric_from_margin_(F, y, N_));

            if (has_valid) {
                predict_tree_on_binned_(trees_.back(), *Xb_valid, N_valid, P_, Xraw_valid, pred_valid_buffer);
                for (int i = 0; i < N_valid; ++i) {
                    F_valid[(size_t)i] += wt_new * pred_valid_buffer[(size_t)i];
                }

                const double valid_metric = compute_metric_from_margin_(F_valid, y_valid, N_valid);
                valid_metric_history_.push_back(valid_metric);

                const bool improved = (valid_metric + cfg_.early_stopping_min_delta) < best_score_;
                if (improved) {
                    best_score_ = valid_metric;
                    best_iteration_ = (int)trees_.size();
                    rounds_without_improve = 0;
                } else if (cfg_.early_stopping_enabled) {
                    ++rounds_without_improve;
                    if (rounds_without_improve >= cfg_.early_stopping_rounds) {
                        early_stopped_ = true;
                        break;
                    }
                }
            } else {
                best_iteration_ = (int)trees_.size();
            }
        }

        if (has_valid && best_iteration_ == 0 && !valid_metric_history_.empty()) {
            best_iteration_ = (int)trees_.size();
            best_score_ = valid_metric_history_.back();
        }

        if (has_valid && cfg_.early_stopping_enabled && best_iteration_ > 0 && best_iteration_ < (int)trees_.size()) {
            trees_.resize((size_t)best_iteration_);
            tree_weights_.resize((size_t)best_iteration_);
            if ((int)train_metric_history_.size() > best_iteration_)
                train_metric_history_.resize((size_t)best_iteration_);
            if ((int)valid_metric_history_.size() > best_iteration_)
                valid_metric_history_.resize((size_t)best_iteration_);
        }
    }

    double apply_dart_normalization_(const std::vector<int>& dropped, std::vector<double>& F,
                                     std::vector<double>& pred_buffer, std::vector<double>* F_valid = nullptr,
                                     const QuantizedDataset* Xb_valid = nullptr, int N_valid = 0,
                                     const double* Xraw_valid = nullptr,
                                     std::vector<double>* pred_valid_buffer = nullptr) {
        const int k = (int)dropped.size();
        const double dropped_scale = double(k) / double(k + 1);
        const double new_tree_scale = 1.0 / double(k + 1);
        const bool use_valid = (F_valid && Xb_valid && N_valid > 0 && pred_valid_buffer);

        for (int t : dropped) {
            predict_tree_on_binned_(trees_[t], *compact_codes_, N_, P_, Xraw_neural_, pred_buffer);

            const double old_w = tree_weights_[t];
            const double new_w = old_w * dropped_scale;
            const double delta = new_w - old_w;

            for (int i = 0; i < N_; ++i) {
                F[i] += delta * pred_buffer[i];
            }
            if (use_valid) {
                predict_tree_on_binned_(trees_[t], *Xb_valid, N_valid, P_, Xraw_valid, *pred_valid_buffer);
                for (int i = 0; i < N_valid; ++i) {
                    (*F_valid)[(size_t)i] += delta * (*pred_valid_buffer)[(size_t)i];
                }
            }

            tree_weights_[t] = new_w;
        }

        return cfg_.learning_rate * new_tree_scale;
    }

    // Scalar overload (backward compat)
    double compute_metric_from_margin_(const std::vector<double>& margin, const double* y, int n) const {
        int K_ = std::max(cfg_.num_classes - 1, 1);
        if (K_ <= 1) {
            // Scalar: old path
            if (!y || n <= 0 || (int)margin.size() < n)
                return std::numeric_limits<double>::infinity();
            if (uses_logloss_derivatives_()) {
                double loss = 0.0;
                for (int i = 0; i < n; ++i) {
                    const double yi = y[i];
                    const double pi = std::clamp(sigmoid_(margin[(size_t)i]), 1e-12, 1.0 - 1e-12);
                    loss += -(yi * std::log(pi) + (1.0 - yi) * std::log(1.0 - pi));
                }
                return loss / std::max(1, n);
            }
            if (cfg_.objective == ForeForestConfig::Objective::BinaryFocalLoss) {
                double loss = 0.0;
                const double gamma = cfg_.focal_gamma;
                for (int i = 0; i < n; ++i) {
                    const auto terms = focal_terms_(margin[i], y[i], gamma);
                    loss -= terms.modulation * terms.log_p;
                }
                return loss / std::max(1, n);
            }
            if (cfg_.objective == ForeForestConfig::Objective::HuberError) {
                double loss = 0.0;
                const double delta = cfg_.huber_delta;
                for (int i = 0; i < n; ++i) {
                    const double d = std::abs(margin[(size_t)i] - y[i]);
                    if (d <= delta) {
                        loss += 0.5 * d * d;
                    } else {
                        loss += delta * (d - 0.5 * delta);
                    }
                }
                return loss / std::max(1, n);
            }
            if (cfg_.objective == ForeForestConfig::Objective::QuantileError) {
                double loss = 0.0;
                const double tau = cfg_.quantile_tau;
                for (int i = 0; i < n; ++i) {
                    const double d = margin[(size_t)i] - y[i];
                    if (d >= 0.0) {
                        loss += (1.0 - tau) * d;
                    } else {
                        loss += tau * (-d);
                    }
                }
                return loss / std::max(1, n);
            }
            double mse = 0.0;
            for (int i = 0; i < n; ++i) {
                const double d = margin[(size_t)i] - y[i];
                mse += d * d;
            }
            return mse / std::max(1, n);
        }

        // Multiclass: margin has K-1 values per sample
        if (!y || n <= 0 || static_cast<int>(margin.size()) < n * K_)
            return std::numeric_limits<double>::infinity();

        double loss = 0.0;
        for (int i = 0; i < n; ++i) {
            const auto row = std::span(margin).subspan(static_cast<size_t>(i) * K_, K_);
            loss += multiclass::logloss(row, static_cast<int>(y[i]));
        }
        return loss / std::max(1, n);
    }

    // ===================== Prediction ===========================
    std::vector<double> predict_input_(const double* X, int N, int P, bool apply_link) const {
        if (!ghs_->binner())
            throw std::runtime_error("ForeForest: model not fitted");
        const bool transform = efb_active_ || ordered_categorical_active_;
        if (P != (transform ? original_P_ : P_))
            throw std::invalid_argument("ForeForest: P mismatch");
        if (N == 0)
            return {};
        if (!X || N < 0)
            throw std::invalid_argument("ForeForest: invalid prediction input");
        std::vector<double> transformed;
        if (transform) {
            transformed = transform_input_(X, N, P);
            X = transformed.data();
        }
        auto codes = ghs_->binner()->prebin_compact(X, N, P_, "hist", -1, executor_.get());
        return finalize_prediction_(predict_from_binned_(*codes, N, P_, X), apply_link);
    }

    std::vector<double> predict_from_binned_(const QuantizedDataset& Xb, int N, int /*P*/,
                                             const double* Xraw_for_neural) const {
        const int outputs = bagging_outputs_();
        const int K_ = outputs > 1 ? outputs : std::max(cfg_.num_classes - 1, 1);
        std::vector<double> out(static_cast<size_t>(N) * static_cast<size_t>(K_), 0.0);
        if (trees_.empty() || N == 0)
            return out;

        const double bagging_scale =
            cfg_.mode == ForeForestConfig::Mode::Bagging ? static_cast<double>(outputs) / trees_.size() : 1.0;
        constexpr int rows_per_batch = 256;
        // Batch prediction is embarrassingly parallel and scales with every
        // core; with automatic threads use the full hardware pool rather than
        // the training executor (sized for training's short phases).
        ParallelExecutor& pool = cfg_.threads > 0 ? *executor_ : *default_parallel_executor();
        Xb.visit_codes([&](auto codes) {
            pool.parallel_for(0, N, rows_per_batch, [&](int row_begin, int row_end) {
                // Traverse one tree for a small tile before fetching the next
                // tree. Each row still accumulates tree weights in model order.
                const int tile_size = P_ <= 64 ? 256 : 128;
                for (int first = row_begin; first < row_end;) {
                    const int last = first + std::min(tile_size, row_end - first);
                    for (size_t t = 0; t < trees_.size(); ++t) {
                        const int c = K_ == 1 ? 0 : static_cast<int>(t % static_cast<size_t>(K_));
                        const double weight = bagging_scale * tree_weights_[t];
                        trees_[t].add_binned_predictions(codes.data() + static_cast<size_t>(first) * P_,
                            first, last - first, Xraw_for_neural, weight,
                            out.data() + static_cast<size_t>(first) * K_ + c, K_);
                    }
                    first = last;
                }
            });
        });
        bag_margins_(out, outputs);
        return out;
    }

    std::vector<double> finalize_prediction_(std::vector<double> out, bool apply_link) const {
        const int margins = std::max(cfg_.num_classes - 1, 1);
        const int rows = static_cast<int>(out.size() / static_cast<size_t>(margins));
        const bool boosting = cfg_.mode != ForeForestConfig::Mode::Bagging;
        const bool binary_link = margins == 1 && boosting && apply_link &&
            (cfg_.objective == ForeForestConfig::Objective::BinaryLogloss ||
             cfg_.objective == ForeForestConfig::Objective::BinaryFocalLoss);
        const bool softmax = margins > 1 && apply_link;
        if (!boosting && !softmax)
            return out;

        const size_t classes = static_cast<size_t>(margins) + 1;
        std::vector<double> probabilities(softmax ? rows * classes : 0);
        executor_->parallel_for(0, rows, std::max(256, 4096 / margins), [&](int begin, int end) {
            for (int row = begin; row < end; ++row) {
                auto values = std::span(out).subspan(static_cast<size_t>(row) * margins, margins);
                if (boosting)
                    for (double& v : values)
                        v += base_score_;
                if (binary_link)
                    values.front() = sigmoid_(values.front());
                if (softmax)
                    multiclass::probabilities(values, std::span(probabilities).subspan(row * classes, classes));
            }
        });
        if (softmax)
            return probabilities;
        return out;
    }

    // Automatic thread count (cfg_.threads == 0). Training is a chain of short
    // parallel phases, so on small data extra threads only add coordination
    // cost. Measured on a 16-core / 32-thread CPU: 8 threads were fastest
    // below ~10M cells (rows x features), 16 up to ~50M, all threads beyond
    // (30k x 16: 0.46s at 8 threads vs 0.67s at 32).
    void size_executor_for_(int N, int P) {
        if (cfg_.threads > 0)
            return;
        const unsigned hardware = std::max(1U, std::thread::hardware_concurrency());
        const double cells = static_cast<double>(N) * static_cast<double>(P);
        const unsigned wanted = std::min(hardware, cells < 10e6 ? 8U : cells < 50e6 ? 16U : hardware);
        if (!executor_ || executor_->thread_count() != wanted)
            executor_ = std::make_shared<ParallelExecutor>(wanted);
    }

    // New tree's predictions on the training rows: read from the leaves the
    // rows were routed to during growth when possible (no traversal), else
    // traverse. Then drop the tree's per-row training state.
    void train_tree_predictions_(UnifiedTree& T, std::vector<double>& dst) {
        if (!T.training_predictions(dst, N_))
            predict_tree_on_binned_(T, *compact_codes_, N_, P_, Xraw_neural_, dst);
        T.finalize_forest_tree_();
    }

    static void predict_tree_on_binned_(const UnifiedTree& T, const QuantizedDataset& Xb, int N, int P,
                                        const double* Xraw_for_neural, std::vector<double>& dst) {
        (void)N;
        (void)P;
        auto v = T.predict(Xb, Xraw_for_neural);
        dst.assign(v.begin(), v.end());
    }

private:
    ForeForestConfig cfg_;
    std::mt19937_64 rng_;

    std::unique_ptr<GradientHistogramSystem> ghs_;
    std::shared_ptr<ParallelExecutor> executor_;
    QuantizedDatasetPtr compact_codes_;
#ifdef FORETREE_HAS_CUDA
    std::unique_ptr<cuda::CudaHistogramEngine> cuda_histogram_engine_;
    std::mutex cuda_training_mutex_;
#endif
    int miss_id_ = -1;

    // Separate raw matrices for different purposes
    const double* Xraw_exact_ = nullptr; // For exact splits (optional, user-provided)
    const uint8_t* Xmiss_exact_ = nullptr;
    const double* Xraw_neural_ = nullptr; // For neural leaves (typically training data)
    const uint8_t* Xmiss_neural_ = nullptr;

    std::vector<int> oob_counts_;
    std::vector<double> oob_predictions_;
    double oob_score_ = std::numeric_limits<double>::quiet_NaN();
    std::vector<UnifiedTree> trees_;
    std::string training_backend_ = "cpu";
    std::string gpu_fallback_reason_;
    std::vector<int32_t> gradients_quantized_;  // per-tree packed levels (quantized training)
    std::vector<double> tree_weights_;
    std::vector<double> train_metric_history_;
    std::vector<double> valid_metric_history_;
    int best_iteration_ = 0;
    double best_score_ = std::numeric_limits<double>::infinity();
    bool early_stopped_ = false;

    int N_ = 0, P_ = 0;
    int original_P_ = 0;
    double base_score_ = 0.0;

    bool efb_active_ = false;
    int efb_input_dim_ = 0;
    std::vector<int> efb_passthrough_features_;
    std::vector<std::vector<int>> efb_bundles_;
    std::vector<std::vector<double>> efb_bundle_offsets_;
    OrderedCategoricalEncoder ordered_categorical_encoder_;
    bool ordered_categorical_active_ = false;
    std::vector<int> ordered_boosting_order_;

    mutable execx::Context ctx_;
};

} // namespace foretree
