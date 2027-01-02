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

#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#include "ankerl/unordered_dense.h"
#include "common/Array.h"
#include "common/FieldData.h"
#include "common/Schema.h"
#include "exec/expression/ExprBatchTestUtils.h"
#include "exec/expression/SmallContainsAny.h"
#include "expr/ITypeExpr.h"
#include "plan/PlanNode.h"
#include "segcore/ChunkedSegmentSealedImpl.h"
#include "segcore/SegcoreConfig.h"
#include "segcore/SegmentSealed.h"
#include "storage/RemoteChunkManagerSingleton.h"
#include "test_utils/Constants.h"
#include "test_utils/DataGen.h"
#include "test_utils/GenExprProto.h"
#include "test_utils/storage_test_utils.h"

namespace milvus {
namespace {

// Rows per chunk. Uneven, so chunk, batch and 64-row word bounds all differ.
constexpr int64_t kChunkRows[] = {1000, 37, 2503};

template <typename T>
T
RandomOf(const std::vector<T>& pool, std::mt19937_64& rng) {
    return pool[rng() % pool.size()];
}

// Values that element type `type` can hold, edges included. The pool is small,
// so a random row often contains a given value, sometimes several times.
template <typename T>
std::vector<T>
ElementPool(DataType type) {
    if constexpr (std::is_same_v<T, int64_t>) {
        const auto edges = [&]() -> std::pair<int64_t, int64_t> {
            switch (type) {
                case DataType::INT8:
                    return {std::numeric_limits<int8_t>::min(),
                            std::numeric_limits<int8_t>::max()};
                case DataType::INT16:
                    return {std::numeric_limits<int16_t>::min(),
                            std::numeric_limits<int16_t>::max()};
                case DataType::INT32:
                    return {std::numeric_limits<int32_t>::min(),
                            std::numeric_limits<int32_t>::max()};
                default:
                    return {std::numeric_limits<int64_t>::min(),
                            std::numeric_limits<int64_t>::max()};
            }
        }();
        std::vector<int64_t> pool{edges.first, edges.second, 0, -1, 1};
        for (int64_t i = 2; i < 40; ++i) {
            pool.push_back(i);
        }
        return pool;
    } else {
        using Limits = std::numeric_limits<T>;
        std::vector<T> pool{Limits::quiet_NaN(),
                            Limits::infinity(),
                            -Limits::infinity(),
                            Limits::lowest(),
                            Limits::max(),
                            Limits::denorm_min(),
                            T(0),
                            -T(0),
                            T(0.1)};
        for (int i = 1; i < 36; ++i) {
            pool.push_back(T(i) / 4);
        }
        return pool;
    }
}

// Filter values: what elements can hold, plus integers that no INT8, INT16 or
// INT32 element equals although their low 32 bits are an ordinary element.
template <typename T>
std::vector<T>
TargetPool(DataType type) {
    auto pool = ElementPool<T>(type);
    if constexpr (std::is_same_v<T, int64_t>) {
        pool.push_back((int64_t{1} << 32) + 5);
        pool.push_back(-(int64_t{1} << 32) + 6);
        pool.push_back(std::numeric_limits<int64_t>::min());
        pool.push_back(std::numeric_limits<int64_t>::max());
    }
    return pool;
}

template <typename T>
ScalarFieldProto
RandomRow(const std::vector<T>& pool,
          DataType type,
          int max_length,
          std::mt19937_64& rng) {
    ScalarFieldProto row;
    const auto length = rng() % (max_length + 1);
    if constexpr (std::is_same_v<T, float>) {
        auto* data = row.mutable_float_data();
        for (size_t i = 0; i < length; ++i) {
            data->add_data(RandomOf(pool, rng));
        }
    } else if constexpr (std::is_same_v<T, double>) {
        auto* data = row.mutable_double_data();
        for (size_t i = 0; i < length; ++i) {
            data->add_data(RandomOf(pool, rng));
        }
    } else if (type == DataType::INT64) {
        auto* data = row.mutable_long_data();
        for (size_t i = 0; i < length; ++i) {
            data->add_data(RandomOf(pool, rng));
        }
    } else {
        auto* data = row.mutable_int_data();
        for (size_t i = 0; i < length; ++i) {
            data->add_data(static_cast<int32_t>(RandomOf(pool, rng)));
        }
    }
    return row;
}

ArrayView
ViewOf(const Array& array, DataType type) {
    return ArrayView(const_cast<char*>(array.data()),
                     array.length(),
                     array.byte_size(),
                     type,
                     array.get_offsets_data());
}

// The lookup that ran for every value set before, and still runs for sets above
// kMaxValues.
template <typename T>
bool
HashContainsAny(const ankerl::unordered_dense::set<T>& values,
                const ArrayView& row) {
    for (int i = 0; i < row.length(); ++i) {
        if (values.find(row.template get_data_unchecked<T>(i)) !=
            values.end()) {
            return true;
        }
    }
    return false;
}

template <typename T>
void
CompareWithHashSet(DataType type) {
    std::mt19937_64 rng(20270101 + static_cast<int>(type));
    const auto elements = ElementPool<T>(type);
    const auto targets = TargetPool<T>(type);
    std::vector<Array> rows;
    for (int i = 0; i < 500; ++i) {
        rows.emplace_back(RandomRow(elements, type, 20, rng));
    }
    size_t matches = 0;
    size_t misses = 0;
    for (size_t count = 0; count <= exec::SmallContainsAny<T>::kMaxValues;
         ++count) {
        for (int round = 0; round < 20; ++round) {
            ankerl::unordered_dense::set<T> values;
            while (values.size() < count) {
                values.insert(RandomOf(targets, rng));
            }
            const exec::SmallContainsAny<T> contains_any(values);
            for (size_t i = 0; i < rows.size(); ++i) {
                const auto row = ViewOf(rows[i], type);
                const auto expected = HashContainsAny(values, row);
                ASSERT_EQ(contains_any(row), expected)
                    << "type " << static_cast<int>(type) << ", " << count
                    << " values, row " << i;
                ++(expected ? matches : misses);
            }
        }
    }
    EXPECT_GT(matches, 1000);
    EXPECT_GT(misses, 1000);
}

struct ArraySegment {
    std::unique_ptr<segcore::SegmentSealed> segment;
    FieldId field_id;
    // nullopt is a null row.
    std::vector<std::optional<Array>> rows;
};

// A sealed segment whose ARRAY field has one chunk per entry of kChunkRows,
// with null rows, empty rows and duplicate elements.
template <typename T>
ArraySegment
MakeArraySegment(DataType type, bool nullable, std::mt19937_64& rng) {
    auto schema = std::make_shared<Schema>();
    const auto pk = schema->AddDebugField("pk", DataType::INT64);
    const auto field_id =
        schema->AddDebugField("array", DataType::ARRAY, type, nullable);
    schema->set_primary_field_id(pk);

    ArraySegment result{
        segcore::CreateSealedSegment(schema,
                                     nullptr,
                                     -1,
                                     segcore::SegcoreConfig::default_config(),
                                     true),
        field_id,
        {}};
    const auto pool = ElementPool<T>(type);
    std::map<FieldId, std::vector<FieldDataPtr>> field_datas;
    int64_t start = 0;
    for (const auto count : kChunkRows) {
        std::vector<int64_t> ids(count);
        std::vector<Array> arrays;
        std::vector<uint8_t> valid_data((count + 7) / 8);
        for (int64_t i = 0; i < count; ++i) {
            ids[i] = start + i;
            arrays.emplace_back(RandomRow(pool, type, 8, rng));
            if (!nullable || rng() % 4 != 0) {
                valid_data[i / 8] |= 1 << (i % 8);
                result.rows.emplace_back(arrays.back());
            } else {
                result.rows.emplace_back(std::nullopt);
            }
        }
        for (const auto id : {RowFieldID, TimestampFieldID, pk}) {
            auto data =
                std::make_shared<FieldData<int64_t>>(DataType::INT64, false);
            data->FillFieldData(ids.data(), count);
            field_datas[id].push_back(std::move(data));
        }
        auto data =
            std::make_shared<FieldData<Array>>(DataType::ARRAY, nullable);
        if (nullable) {
            data->FillFieldData(arrays.data(), valid_data.data(), count, 0);
        } else {
            data->FillFieldData(arrays.data(), count);
        }
        field_datas[field_id].push_back(std::move(data));
        start += count;
    }
    const auto chunk_manager =
        storage::RemoteChunkManagerSingleton::GetInstance()
            .GetRemoteChunkManager();
    for (auto& [id, data] : field_datas) {
        result.segment->LoadFieldData(
            PrepareSingleFieldInsertBinlog(kCollectionID,
                                           kPartitionID,
                                           kSegmentID,
                                           id.get(),
                                           data,
                                           chunk_manager));
    }
    return result;
}

template <typename T>
void
CheckContainsAnyExpr(DataType type, bool nullable) {
    std::mt19937_64 rng(7 + static_cast<int>(type) * 2 + nullable);
    const auto data = MakeArraySegment<T>(type, nullable, rng);
    ASSERT_EQ(data.segment->num_chunk_data(data.field_id),
              std::size(kChunkRows));
    const int64_t num_rows = data.rows.size();
    const auto targets = TargetPool<T>(type);

    // Out of order, with duplicates and jumps between chunks.
    exec::OffsetVector offsets;
    for (int i = 0; i < 700; ++i) {
        offsets.emplace_back(static_cast<int32_t>(rng() % num_rows));
    }

    test::ExprBatchSizeGuard batch_size(800);
    // Both sides of the switch between direct comparison and the hash set.
    for (const size_t count : {1, 2, 3, 5, 8, 9, 16}) {
        ankerl::unordered_dense::set<T> values;
        while (values.size() < count) {
            values.insert(RandomOf(targets, rng));
        }
        std::vector<proto::plan::GenericValue> literals;
        for (const T value : values) {
            auto& literal = literals.emplace_back();
            if constexpr (std::is_same_v<T, int64_t>) {
                literal.set_int64_val(value);
            } else {
                literal.set_float_val(value);
            }
            literals.push_back(literals.back());  // A repeated literal.
        }
        const auto expected = [&](int64_t row) {
            return data.rows[row].has_value() &&
                   HashContainsAny(values, ViewOf(*data.rows[row], type));
        };
        for (const auto op :
             {proto::plan::JSONContainsExpr_JSONOp_Contains,
              proto::plan::JSONContainsExpr_JSONOp_ContainsAny}) {
            const auto expr = std::make_shared<expr::JsonContainsExpr>(
                expr::ColumnInfo(
                    data.field_id, DataType::ARRAY, type, {}, nullable),
                op,
                true,
                literals);
            const auto label = "type " +
                               std::to_string(static_cast<int>(type)) +
                               ", nullable " + std::to_string(nullable) + ", " +
                               std::to_string(count) + " values, row ";
            const auto scanned =
                test::EvalExprInBatches(expr, data.segment.get(), num_rows)
                    .result;
            ASSERT_EQ(scanned->size(), num_rows);
            BitsetTypeView bits(scanned->GetRawData(), num_rows);
            BitsetTypeView valid(scanned->GetValidRawData(), num_rows);
            for (int64_t row = 0; row < num_rows; ++row) {
                ASSERT_EQ(bits[row], expected(row)) << label << row;
                ASSERT_EQ(valid[row], data.rows[row].has_value())
                    << label << row;
            }

            const auto plan = std::make_shared<plan::FilterBitsNode>(
                DEFAULT_PLANNODE_ID, expr);
            const auto by_offsets = test::gen_filter_res(plan.get(),
                                                         data.segment.get(),
                                                         num_rows,
                                                         MAX_TIMESTAMP,
                                                         &offsets);
            ASSERT_EQ(by_offsets->size(), offsets.size());
            BitsetTypeView offset_bits(by_offsets->GetRawData(),
                                       by_offsets->size());
            for (size_t i = 0; i < offsets.size(); ++i) {
                ASSERT_EQ(offset_bits[i], expected(offsets[i]))
                    << label << offsets[i] << " by offset";
            }
        }
    }
}

}  // namespace

TEST(SmallContainsAnyTest, MatchesHashSetOnRandomRows) {
    CompareWithHashSet<int64_t>(DataType::INT8);
    CompareWithHashSet<int64_t>(DataType::INT16);
    CompareWithHashSet<int64_t>(DataType::INT32);
    CompareWithHashSet<int64_t>(DataType::INT64);
    CompareWithHashSet<float>(DataType::FLOAT);
    CompareWithHashSet<double>(DataType::DOUBLE);
}

TEST(SmallContainsAnyTest, ConvertsOtherStoredTypesLikeArrayView) {
    // A row whose stored type differs from the filter's is converted element
    // by element, as get_data_unchecked does.
    ScalarFieldProto row;
    for (const float value : {1.5F, 7.0F, -3.0F}) {
        row.mutable_float_data()->add_data(value);
    }
    const Array array(row);
    const auto view = ViewOf(array, DataType::FLOAT);
    EXPECT_TRUE(exec::SmallContainsAny<double>(std::vector<double>{7})(view));
    EXPECT_TRUE(exec::SmallContainsAny<int64_t>(std::vector<int64_t>{1})(view));
    EXPECT_FALSE(
        exec::SmallContainsAny<int64_t>(std::vector<int64_t>{2, 3})(view));
    EXPECT_FALSE(
        exec::SmallContainsAny<int64_t>(std::vector<int64_t>{1})(ArrayView{}));
}

TEST(SmallContainsAnyTest, RejectsMoreValuesThanTheLimit) {
    const std::vector<int64_t> values(
        exec::SmallContainsAny<int64_t>::kMaxValues + 1);
    EXPECT_THROW(exec::SmallContainsAny<int64_t>{values}, SegcoreError);
}

TEST(SmallContainsAnyTest, ArrayContainsAcrossChunksMatchesHashSet) {
    for (const bool nullable : {false, true}) {
        CheckContainsAnyExpr<int64_t>(DataType::INT8, nullable);
        CheckContainsAnyExpr<int64_t>(DataType::INT16, nullable);
        CheckContainsAnyExpr<int64_t>(DataType::INT32, nullable);
        CheckContainsAnyExpr<int64_t>(DataType::INT64, nullable);
        CheckContainsAnyExpr<float>(DataType::FLOAT, nullable);
        CheckContainsAnyExpr<double>(DataType::DOUBLE, nullable);
    }
}

}  // namespace milvus
