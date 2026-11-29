#pragma once

#include <algorithm>
#include <cmath>
#include <span>

namespace foretree::multiclass {

// The reference class has a fixed logit of zero and no stored margin.
inline double log_normalizer(std::span<const double> margins) {
    const double peak = std::max(0.0, *std::max_element(margins.begin(), margins.end()));
    double total = std::exp(-peak);
    for (double margin : margins)
        total += std::exp(margin - peak);
    return peak + std::log(total);
}

// A boosting round changes one logit at a time. Remove its old mass
// while computing the gradient, then add its new mass after fitting.
// Rebuild once per round to bound roundoff across long training runs.
inline double take_class_probability(std::span<const double> margins, int c, double& mass) {
    const double old = std::exp(margins[c]);
    if (c == 0) {
        mass = 1.0;
        for (double m : margins)
            mass += std::exp(m);
    }
    if (std::isfinite(mass) && old <= 0.9 * mass) {
        const double probability = old / mass;
        mass -= old;
        return probability;
    }

    // Subtraction would lose the smaller terms, or the unscaled sum
    // overflowed. Compute the probability with scaled exponentials.
    const double peak = std::max(0.0, *std::max_element(margins.begin(), margins.end()));
    double scaled = std::exp(-peak);
    mass = 1.0;
    for (size_t j = 0; j < margins.size(); ++j) {
        scaled += std::exp(margins[j] - peak);
        if (j != static_cast<size_t>(c))
            mass += std::exp(margins[j]);
    }
    return std::exp(margins[c] - peak) / scaled;
}

inline double logloss(std::span<const double> margins, int label) {
    const double target = label == static_cast<int>(margins.size()) ? 0.0 : margins[label];
    return log_normalizer(margins) - target;
}

inline void probabilities(std::span<const double> margins, std::span<double> output) {
    const double peak = std::max(0.0, *std::max_element(margins.begin(), margins.end()));
    double total = 0.0;
    for (size_t c = 0; c < margins.size(); ++c) {
        output[c] = std::exp(margins[c] - peak);
        total += output[c];
    }
    output.back() = std::exp(-peak);
    total += output.back();
    for (double& probability : output)
        probability /= total;
}

} // namespace foretree::multiclass
