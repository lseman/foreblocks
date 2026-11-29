#include "foretree/ensemble/multiclass.hpp"

#include <cassert>
#include <vector>

int main() {
    std::vector<double> margins = {800., 800., -1000., -10., 0., 710., 37.};
    std::vector<double> probabilities(margins.size() + 1);
    double mass = 0.0;
    for (int round = 0; round < 40; ++round) {
        for (int c = 0; c < static_cast<int>(margins.size()); ++c) {
            foretree::multiclass::probabilities(margins, probabilities);
            const double p = foretree::multiclass::take_class_probability(margins, c, mass);
            assert(std::abs(p - probabilities[c]) < 1e-13);
            margins[c] = std::sin(round + 3 * c) * (round % 2 == 0 ? 15.0 : 900.0);
            mass += std::exp(margins[c]);
        }
    }
}
