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

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "common/FieldData.h"
#include "common/OpContext.h"
#include "common/Schema.h"
#include "common/Types.h"
#include "segcore/ChunkedSegmentSealedImpl.h"
#include "segcore/SegcoreConfig.h"
#include "segcore/SegmentSealed.h"
#include "segcore/Utils.h"
#include "storage/RemoteChunkManagerSingleton.h"
#include "test_utils/Constants.h"
#include "test_utils/DataGen.h"
#include "test_utils/storage_test_utils.h"

// bulk_subscript copies selected rows of a loaded column. These tests compare
// every output form with the rows that were loaded, for all scalar types, over
// several chunks, with null rows and the edge values of each type.

namespace milvus::segcore {
namespace {

// Uneven, so positions within a chunk differ from row offsets.
constexpr int64_t kChunkRows[] = {1000, 1, 2503, 300};

template <typename T>
T
RandomValue(std::mt19937_64& rng) {
    if constexpr (std::is_same_v<T, std::string>) {
        // Empty, short, longer than the inline buffer of std::string, and
        // embedded zeros.
        static const std::string kSpecial[] = {
            "", std::string("a\0b", 3), std::string(300, 'x')};
        const auto kind = rng() % 8;
        return kind < 3 ? kSpecial[kind]
                        : "value_" + std::to_string(rng() % 100000) +
                              std::string(rng() % 20, 'p');
    } else if constexpr (std::is_same_v<T, bool>) {
        return rng() % 2 == 0;
    } else {
        using Limits = std::numeric_limits<T>;
        switch (rng() % 10) {
            case 0:
                return Limits::lowest();
            case 1:
                return Limits::max();
            case 2:
                return T(0);
            case 3:
                // -0.0 and NaN must keep their bits.
                return std::is_floating_point_v<T> ? T(-0.0) : T(-1);
            case 4:
                return std::is_floating_point_v<T> ? Limits::quiet_NaN() : T(1);
            default:
                return static_cast<T>(static_cast<int64_t>(rng()));
        }
    }
}

template <typename T>
bool
SameBits(const T& a, const T& b) {
    if constexpr (std::is_same_v<T, std::string>) {
        return a == b;
    } else {
        return std::memcmp(&a, &b, sizeof(T)) == 0;
    }
}

template <typename T>
class SubscriptCase {
 public:
    SubscriptCase(DataType type, bool nullable, std::mt19937_64& rng)
        : type_(type), nullable_(nullable) {
        auto schema = std::make_shared<Schema>();
        const auto pk = schema->AddDebugField("pk", DataType::INT64);
        field_id_ = schema->AddDebugField("value", type, nullable);
        schema->set_primary_field_id(pk);
        segment_ = CreateSealedSegment(
            schema, nullptr, -1, SegcoreConfig::default_config(), true);

        std::map<FieldId, std::vector<FieldDataPtr>> field_datas;
        int64_t start = 0;
        for (const auto count : kChunkRows) {
            std::vector<int64_t> ids(count);
            auto values = std::make_unique<T[]>(count);
            std::vector<uint8_t> valid_data((count + 7) / 8);
            for (int64_t i = 0; i < count; ++i) {
                ids[i] = start + i;
                values[i] = RandomValue<T>(rng);
                const bool valid = !nullable || rng() % 3 != 0;
                valid_data[i / 8] |= valid << (i % 8);
                values_.push_back(values[i]);
                valid_.push_back(valid);
            }
            for (const auto id : {RowFieldID, TimestampFieldID, pk}) {
                auto data = std::make_shared<FieldData<int64_t>>(
                    DataType::INT64, false);
                data->FillFieldData(ids.data(), count);
                field_datas[id].push_back(std::move(data));
            }
            auto data = std::make_shared<FieldData<T>>(type, nullable);
            if (nullable) {
                data->FillFieldData(values.get(), valid_data.data(), count, 0);
            } else {
                data->FillFieldData(values.get(), count);
            }
            field_datas[field_id_].push_back(std::move(data));
            start += count;
        }
        const auto chunk_manager =
            storage::RemoteChunkManagerSingleton::GetInstance()
                .GetRemoteChunkManager();
        for (auto& [id, data] : field_datas) {
            segment_->LoadFieldData(
                PrepareSingleFieldInsertBinlog(kCollectionID,
                                               kPartitionID,
                                               kSegmentID,
                                               id.get(),
                                               data,
                                               chunk_manager));
        }
    }

    void
    Check(std::mt19937_64& rng) const {
        ASSERT_EQ(segment_->num_chunk_data(field_id_), std::size(kChunkRows));
        const auto num_rows = static_cast<int64_t>(values_.size());
        std::vector<int64_t> offsets;
        // Ascending and sparse, as after a filter.
        for (int64_t row = 0; row < num_rows; ++row) {
            if (rng() % 20 == 0) {
                offsets.push_back(row);
            }
        }
        CheckOffsets(offsets);
        // Any order with repeats, as after ORDER BY or a vector search.
        for (const int count : {1, 15, 16, 17, 1000}) {
            offsets.clear();
            for (int i = 0; i < count; ++i) {
                offsets.push_back(static_cast<int64_t>(rng() % num_rows));
            }
            CheckOffsets(offsets);
        }
    }

 private:
    void
    CheckOffsets(const std::vector<int64_t>& offsets) const {
        if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, int16_t>) {
            CheckTyped<T>(offsets, true);
            CheckTyped<int32_t>(offsets, false);
        } else {
            CheckTyped<T>(offsets, false);
        }
        CheckDataArray(offsets);
    }

    // The output of projections, grouped aggregation and ORDER BY. Null rows
    // must be reported and their output left alone.
    template <typename Out>
    void
    CheckTyped(const std::vector<int64_t>& offsets, bool small_int_raw) const {
        const auto count = static_cast<int64_t>(offsets.size());
        auto output = std::make_unique<Out[]>(count);
        Out untouched{};
        if constexpr (std::is_same_v<Out, std::string>) {
            untouched = "untouched";
        } else if constexpr (!std::is_same_v<Out, bool>) {
            untouched = Out(77);
        }
        std::fill_n(output.get(), count, untouched);
        TargetBitmap validity(count, true);
        OpContext op_ctx;
        segment_->bulk_subscript(&op_ctx,
                                 field_id_,
                                 type_,
                                 offsets.data(),
                                 count,
                                 output.get(),
                                 validity,
                                 small_int_raw);
        for (int64_t i = 0; i < count; ++i) {
            const auto row = offsets[i];
            ASSERT_EQ(validity[i], valid_[row]) << Label(i, row);
            const Out expected = valid_[row] ? Out(T(values_[row])) : untouched;
            ASSERT_TRUE(SameBits<Out>(output[i], expected)) << Label(i, row);
        }
    }

    // The output of search and query results.
    void
    CheckDataArray(const std::vector<int64_t>& offsets) const {
        const auto count = static_cast<int64_t>(offsets.size());
        OpContext op_ctx;
        const auto result =
            segment_->bulk_subscript(&op_ctx, field_id_, offsets.data(), count);
        const auto validity = GetFieldDataRowValidData(*result);
        if (nullable_) {
            ASSERT_EQ(validity.size(), count);
        }
        for (int64_t i = 0; i < count; ++i) {
            const auto row = offsets[i];
            if (nullable_) {
                ASSERT_EQ(validity[i], valid_[row]) << Label(i, row);
            }
            if (!valid_[row]) {
                continue;
            }
            const T expected = values_[row];
            const auto& scalars = result->scalars();
            if constexpr (std::is_same_v<T, std::string>) {
                ASSERT_EQ(scalars.string_data().data(i), expected)
                    << Label(i, row);
            } else if constexpr (std::is_same_v<T, bool>) {
                ASSERT_EQ(scalars.bool_data().data(i), expected)
                    << Label(i, row);
            } else if constexpr (std::is_same_v<T, int64_t>) {
                ASSERT_EQ(scalars.long_data().data(i), expected)
                    << Label(i, row);
            } else if constexpr (std::is_same_v<T, float>) {
                ASSERT_TRUE(SameBits<T>(scalars.float_data().data(i), expected))
                    << Label(i, row);
            } else if constexpr (std::is_same_v<T, double>) {
                ASSERT_TRUE(
                    SameBits<T>(scalars.double_data().data(i), expected))
                    << Label(i, row);
            } else {
                ASSERT_EQ(scalars.int_data().data(i), expected)
                    << Label(i, row);
            }
        }
    }

    std::string
    Label(int64_t position, int64_t row) const {
        return "type " + std::to_string(static_cast<int>(type_)) +
               ", position " + std::to_string(position) + ", row " +
               std::to_string(row);
    }

    DataType type_;
    bool nullable_;
    FieldId field_id_{0};
    std::unique_ptr<SegmentSealed> segment_;
    std::vector<T> values_;
    std::vector<bool> valid_;
};

template <typename T>
void
CheckSubscript(DataType type) {
    for (const bool nullable : {false, true}) {
        SCOPED_TRACE(nullable);
        std::mt19937_64 rng(static_cast<int>(type) * 2 + nullable);
        const SubscriptCase<T> segment(type, nullable, rng);
        segment.Check(rng);
    }
}

}  // namespace

TEST(ChunkedSegmentSealedSubscriptTest, FixedWidthRowsMatchLoadedRows) {
    CheckSubscript<bool>(DataType::BOOL);
    CheckSubscript<int8_t>(DataType::INT8);
    CheckSubscript<int16_t>(DataType::INT16);
    CheckSubscript<int32_t>(DataType::INT32);
    CheckSubscript<int64_t>(DataType::INT64);
    CheckSubscript<float>(DataType::FLOAT);
    CheckSubscript<double>(DataType::DOUBLE);
}

TEST(ChunkedSegmentSealedSubscriptTest, StringRowsMatchLoadedRows) {
    CheckSubscript<std::string>(DataType::VARCHAR);
}

}  // namespace milvus::segcore
