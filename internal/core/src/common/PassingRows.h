// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#pragma once

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>

#include "common/Types.h"

namespace milvus {

// Calls visit(row) with each passing row of a filter bitset, whose bit is 0, in
// ascending order until it returns false.
template <typename Visit>
inline void
VisitPassingRows(const BitsetTypeView& bitset, Visit&& visit) {
    // Searching once per 64 rows is cheap for dense selections, and starting at
    // a passing row skips the gaps in sparse ones.
    auto next = bitset.find_first(false);
    while (next.has_value()) {
        const size_t begin = *next;
        const size_t rows = std::min<size_t>(64, bitset.size() - begin);
        uint64_t passing =
            ~bitset.read(begin, rows) & (~uint64_t{0} >> (64 - rows));
        for (; passing != 0; passing &= passing - 1) {
            if (!visit(begin + std::countr_zero(passing))) {
                return;
            }
        }
        next = bitset.find_next(begin + rows - 1, false);
    }
}

}  // namespace milvus
