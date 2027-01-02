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

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#include "common/Array.h"
#include "common/EasyAssert.h"
#include "common/Types.h"

namespace milvus {
namespace exec {

// Whether any element of a numeric array row equals one of a few values.
//
// A filter usually has one or a few values, and comparing an element with each
// of them costs less than hashing it. On Graviton4 the hash set is as fast at
// 16 values and much faster at 32, so callers keep it above kMaxValues.
//
// Values match by ==, as in the hash set: NaN matches nothing, -0.0 equals 0.0.
template <typename T>
class SmallContainsAny {
    static_assert(std::is_same_v<T, int64_t> || std::is_same_v<T, float> ||
                  std::is_same_v<T, double>);

 public:
    static constexpr size_t kMaxValues = 8;

    // values: at most kMaxValues values of type T, duplicates allowed.
    template <typename Values>
    explicit SmallContainsAny(const Values& values) {
        AssertInfo(values.size() <= kMaxValues,
                   "{} values exceed the direct comparison limit {}",
                   values.size(),
                   kMaxValues);
        for (const T value : values) {
            values_.Add(value);
            if constexpr (std::is_same_v<T, int64_t>) {
                // INT8, INT16 and INT32 elements are stored as int32, and no
                // stored element equals a value outside that range.
                if (value >= std::numeric_limits<int32_t>::min() &&
                    value <= std::numeric_limits<int32_t>::max()) {
                    int32_values_.Add(static_cast<int32_t>(value));
                }
            }
        }
        values_.Pad();
        int32_values_.Pad();
    }

    bool
    operator()(const ArrayView& row) const {
        const auto type = row.get_element_type();
        if constexpr (std::is_same_v<T, int64_t>) {
            if (type == DataType::INT64) {
                return values_.MatchAny(row.data(), row.length());
            }
            if (type == DataType::INT8 || type == DataType::INT16 ||
                type == DataType::INT32) {
                return int32_values_.MatchAny(row.data(), row.length());
            }
        } else if (type == (std::is_same_v<T, float> ? DataType::FLOAT
                                                     : DataType::DOUBLE)) {
            return values_.MatchAny(row.data(), row.length());
        }
        // Another stored type: let the row convert each element to T.
        for (int i = 0; i < row.length(); ++i) {
            const T element = row.template get_data_unchecked<T>(i);
            if (values_.MatchAny(&element, 1)) {
                return true;
            }
        }
        return false;
    }

 private:
    template <typename Stored>
    struct ValueList {
        std::array<Stored, kMaxValues> values{};
        size_t count = 0;

        void
        Add(Stored value) {
            values[count++] = value;
        }

        // Repeat the last value up to the next power of two, so that the
        // comparisons per element are a compile-time constant.
        void
        Pad() {
            while (count & (count - 1)) {
                values[count] = values[count - 1];
                ++count;
            }
        }

        bool
        MatchAny(const void* elements, int length) const {
            switch (count) {
                case 0:
                    return false;
                case 1:
                    return MatchAnyOf<1>(elements, length);
                case 2:
                    return MatchAnyOf<2>(elements, length);
                case 4:
                    return MatchAnyOf<4>(elements, length);
                default:
                    return MatchAnyOf<kMaxValues>(elements, length);
            }
        }

        template <size_t N>
        bool
        MatchAnyOf(const void* elements, int length) const {
            const auto* data = static_cast<const char*>(elements);
            for (int i = 0; i < length; ++i) {
                // Array payloads may be unaligned.
                Stored element;
                std::memcpy(
                    &element, data + i * sizeof(Stored), sizeof(Stored));
                bool matched = false;
                for (size_t k = 0; k < N; ++k) {
                    matched |= element == values[k];
                }
                if (matched) {
                    return true;
                }
            }
            return false;
        }
    };

    ValueList<T> values_;
    ValueList<int32_t> int32_values_;
};

}  // namespace exec
}  // namespace milvus
