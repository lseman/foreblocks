#include <algorithm>
#include <cassert>
#include <vector>
#include <numeric>

#include "foretree/tree/row_partitioner.hpp"

int main() {
    std::vector<int> rows = {90, 1, 2, 3, 4, 5, 91};
    const int middle = foretree::RowPartitioner::partition(rows, 1, 6, [](int row) { return row % 2 == 0; });

    assert(middle == 3);
    assert(rows.front() == 90);
    assert(rows.back() == 91);
    assert(std::all_of(rows.begin() + 1, rows.begin() + middle, [](int row) { return row % 2 == 0; }));
    assert(std::none_of(rows.begin() + middle, rows.begin() + 6, [](int row) { return row % 2 == 0; }));

    foretree::ParallelExecutor workers(4);
    std::vector<int> scratch;
    for (int size : {0, 1, 4095, 16383, 16384, 32771}) {
        for (int threshold : {0, 1, 9, 17}) {
            std::vector<int> input(size + 6);
            std::iota(input.begin(), input.end(), 0);
            auto expected = input;
            const auto predicate = [threshold](int row) { return row % 17 < threshold; };
            const auto split = std::stable_partition(expected.begin() + 3, expected.end() - 3, predicate);
            const int actual = foretree::RowPartitioner::stable_partition(
                input, scratch, 3, size + 3, predicate, &workers);
            assert(actual == split - expected.begin());
            assert(input == expected);
        }
    }
}
