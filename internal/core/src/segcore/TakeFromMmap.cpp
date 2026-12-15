// Copyright (C) 2019-2020 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License

#include "segcore/ChunkedSegmentSealedImpl.h"

#include <arrow/api.h>
#include <fcntl.h>
#include <folly/File.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "common/Chunk.h"
#include "common/ChunkTarget.h"
#include "mmap/ChunkedColumnGroup.h"
#include "monitor/Monitor.h"
#include "segcore/Utils.h"

namespace milvus::segcore {
namespace {

constexpr size_t kAlignment = ChunkTarget::ALIGNED_SIZE;
constexpr size_t kMaxRead = 1 << 20;

struct ReadRange {
    size_t offset;
    size_t length;
    uint8_t* dst;
};

// One descriptor per pinned group file, shared by all its projected columns
// and both passes of string reads. No buffered fallback on unsupported hosts.
class DirectFile {
 public:
    explicit DirectFile(const ChunkMmapGuard& guard) : size_(guard.size()) {
#ifdef O_DIRECT
        int fd;
        do {
            fd = ::open(guard.file_path().c_str(),
                        O_RDONLY | O_CLOEXEC | O_DIRECT);
        } while (fd < 0 && errno == EINTR);
        if (fd < 0) {
            return;
        }
        folly::File file(fd, true);
        struct stat st;
        int rc;
        do {
            rc = ::fstat(fd, &st);
        } while (rc < 0 && errno == EINTR);
        if (rc != 0 || !S_ISREG(st.st_mode) || st.st_size < 0 ||
            static_cast<size_t>(st.st_size) != size_ ||
            size_ % kAlignment != 0) {
            return;
        }
        file_ = std::move(file);
#endif
    }

    // Input ranges are in file order. Expand to pages, merge overlapping
    // and touching pages, and scatter only the requested bytes. A single
    // logical range can span more than one bounded read.
    bool
    Read(const std::vector<ReadRange>& ranges,
         OpContext* ctx,
         int64_t segment_id) {
        if (!file_) {
            return false;
        }
        for (const auto& r : ranges) {
            if (r.offset > size_ || r.length > size_ - r.offset) {
                return false;
            }
        }
        size_t start = 0, end = 0;
        for (size_t i = 0; i < ranges.size(); ++i) {
            const auto& r = ranges[i];
            size_t copied = 0;
            while (copied < r.length) {
                auto pos = r.offset + copied;
                if (pos >= end) {
                    start = pos & ~(kAlignment - 1);
                    end = start;
                    const auto limit =
                        start + std::min(kMaxRead, size_ - start);
                    for (size_t j = i; j < ranges.size() && end < limit; ++j) {
                        const auto& next = ranges[j];
                        if ((next.offset & ~(kAlignment - 1)) > end) {
                            break;
                        }
                        auto aligned_end =
                            (next.offset + next.length + kAlignment - 1) &
                            ~(kAlignment - 1);
                        end = std::min(limit, std::max(end, aligned_end));
                    }
                    if (!ReadAligned(start, end - start, ctx, segment_id)) {
                        return false;
                    }
                }
                if (pos < start) {
                    return false;
                }
                auto bytes = std::min(r.length - copied, end - pos);
                std::memcpy(
                    r.dst + copied, buffer_.get() + (pos - start), bytes);
                copied += bytes;
            }
        }
        return true;
    }

 private:
    bool
    ReadAligned(size_t offset,
                size_t length,
                OpContext* ctx,
                int64_t segment_id) {
        if (!buffer_) {
            void* ptr = nullptr;
            if (::posix_memalign(&ptr, kAlignment, std::min(size_, kMaxRead)) !=
                0) {
                return false;
            }
            buffer_.reset(static_cast<uint8_t*>(ptr));
        }
        ssize_t bytes;
        do {
            CheckCancellation(ctx, segment_id, "Take pread");
            milvus::monitor::internal_core_take_pread.Increment();
            milvus::monitor::internal_core_take_aligned_bytes.Increment(length);
            bytes = ::pread(file_.fd(), buffer_.get(), length, offset);
        } while (bytes < 0 && errno == EINTR);
        return bytes == static_cast<ssize_t>(length);
    }

    size_t size_;
    folly::File file_;
    std::unique_ptr<uint8_t, decltype(&std::free)> buffer_{nullptr, &std::free};
};

bool
SupportsDirectTake(const FieldMeta& meta) {
    switch (meta.get_data_type()) {
        case DataType::BOOL:
        case DataType::INT8:
        case DataType::INT16:
        case DataType::INT32:
        case DataType::INT64:
        case DataType::FLOAT:
        case DataType::DOUBLE:
        case DataType::VARCHAR:
        case DataType::STRING:
            return true;
        case DataType::VECTOR_FLOAT:
            return !meta.is_nullable();
        default:
            return false;
    }
}

std::shared_ptr<arrow::Buffer>
PackBits(const std::vector<uint8_t>& values) {
    std::vector<uint8_t> bits((values.size() + 7) / 8);
    for (size_t i = 0; i < values.size(); ++i) {
        if (values[i]) {
            arrow::bit_util::SetBit(bits.data(), i);
        }
    }
    return arrow::Buffer::FromVector(std::move(bits));
}

// Use only address differences from the live mapping. Reading the bitmap,
// offsets or payload via a mapped pointer here would fault pages into cache.
std::shared_ptr<arrow::Array>
ReadColumnChunk(DirectFile& file,
                Chunk& chunk,
                const arrow::Field& field,
                std::span<const int64_t> rows,
                OpContext* ctx,
                int64_t segment_id) {
    const auto* guard = chunk.MmapGuard();
    const size_t base = chunk.RawData() - guard->get_ptr();
    const size_t size = chunk.Size();
    if (base > guard->size() || size > guard->size() - base ||
        rows.front() < 0 || rows.back() >= chunk.RowNums()) {
        return nullptr;
    }
    const auto count = rows.size();
    std::vector<ReadRange> ranges;
    ranges.reserve(count * (field.nullable() ? 2 : 1));
    std::vector<uint8_t> validity;
    if (field.nullable()) {
        if (static_cast<size_t>(rows.back() / 8) >= size) {
            return nullptr;
        }
        validity.resize(count);
        for (size_t i = 0; i < count; ++i) {
            ranges.push_back({base + rows[i] / 8, 1, &validity[i]});
        }
    }

    const auto& type = field.type();
    const bool is_bool = type->id() == arrow::Type::BOOL;
    const bool is_string = type->id() == arrow::Type::STRING;
    std::vector<uint8_t> values;
    struct StringRange {
        uint32_t begin, end;
    };
    std::vector<StringRange> strings;
    size_t payload = 0;
    if (is_string) {
        auto* str = dynamic_cast<StringChunk*>(&chunk);
        if (!str) {
            return nullptr;
        }
        const size_t offsets =
            reinterpret_cast<const char*>(str->Offsets()) - chunk.RawData();
        if (offsets > size || (size - offsets) / sizeof(uint32_t) <=
                                  static_cast<size_t>(chunk.RowNums())) {
            return nullptr;
        }
        payload = offsets + (chunk.RowNums() + 1) * sizeof(uint32_t);
        strings.resize(count);
        for (size_t i = 0; i < count; ++i) {
            ranges.push_back({base + offsets + rows[i] * sizeof(uint32_t),
                              2 * sizeof(uint32_t),
                              reinterpret_cast<uint8_t*>(&strings[i])});
        }
    } else {
        const size_t width = is_bool ? sizeof(bool) : type->byte_width();
        const size_t data = chunk.Data() - chunk.RawData();
        if (!width || data > size ||
            (size - data) / width < static_cast<size_t>(chunk.RowNums())) {
            return nullptr;
        }
        values.resize(count * width);
        for (size_t i = 0; i < count; ++i) {
            ranges.push_back({base + data + rows[i] * width,
                              width,
                              values.data() + i * width});
        }
    }
    if (!file.Read(ranges, ctx, segment_id)) {
        return nullptr;
    }

    std::vector<std::shared_ptr<arrow::Buffer>> buffers{nullptr};
    if (field.nullable()) {
        for (size_t i = 0; i < count; ++i) {
            validity[i] = (validity[i] >> (rows[i] & 7)) & 1;
        }
        buffers[0] = PackBits(validity);
    }
    if (is_string) {
        // StringChunk stores absolute offsets within the sub-chunk. Arrow
        // needs offsets relative to the compact, selected payload instead.
        std::vector<int32_t> offsets(count + 1);
        size_t previous = payload;
        for (size_t i = 0; i < count; ++i) {
            auto [begin, end] = strings[i];
            if (begin < previous || end < begin || end >= size ||
                end - begin >
                    std::numeric_limits<int32_t>::max() - offsets[i]) {
                return nullptr;
            }
            offsets[i + 1] = offsets[i] + (end - begin);
            previous = end;
        }
        values.resize(offsets.back());
        ranges.clear();
        for (size_t i = 0; i < count; ++i) {
            auto [begin, end] = strings[i];
            if (end > begin) {
                ranges.push_back(
                    {base + begin, end - begin, values.data() + offsets[i]});
            }
        }
        if (!file.Read(ranges, ctx, segment_id)) {
            return nullptr;
        }
        buffers.push_back(arrow::Buffer::FromVector(std::move(offsets)));
    }
    buffers.push_back(is_bool ? PackBits(values)
                              : arrow::Buffer::FromVector(std::move(values)));
    return arrow::MakeArray(
        arrow::ArrayData::Make(type, count, std::move(buffers)));
}

struct LocalColumn {
    FieldId id;
    std::shared_ptr<arrow::Field> field;
    arrow::ArrayVector chunks;

    void
    Fail() {
        if (field) {
            milvus::monitor::internal_core_take_direct_io_fallback.Increment();
            field.reset();
            chunks.clear();
        }
    }
};

void
ReadGroup(const ChunkedColumnGroup& group,
          const std::vector<LocalColumn*>& columns,
          const std::vector<int64_t>& offsets,
          OpContext* ctx,
          int64_t segment_id) {
    if (!group.IsMaterialized() || offsets.front() < 0 ||
        offsets.back() >= group.NumRows()) {
        return;
    }
    // All projected fields in this group share chunk boundaries and files.
    // Check the whole selection before taking even the first pin.
    std::vector<cachinglayer::cid_t> cids;
    std::vector<int64_t> rows;
    rows.reserve(offsets.size());
    for (auto offset : offsets) {
        auto [cid, row] = group.GetChunkIDByOffset(offset);
        if (cids.empty() || cids.back() != cid) {
            cids.push_back(cid);
        }
        rows.push_back(row);
    }
    if (!group.CellsLoaded(cids)) {
        return;
    }

    // IsCached is a hint. Eviction before pin can cause a rare reload.
    // Isolate pin accounting so other users of ctx cannot look like a miss.
    OpContext pin_ctx;
    if (ctx) {
        pin_ctx.cancellation_token = ctx->cancellation_token;
        pin_ctx.runtime_load_priority = ctx->runtime_load_priority;
        pin_ctx.trace_context = ctx->trace_context;
        pin_ctx.trace_span = ctx->trace_span;
    }
    size_t first = 0;
    for (auto cid : cids) {
        CheckCancellation(ctx, segment_id, "Take pin");
        PinWrapper<GroupChunk*> pin{nullptr};
        try {
            pin = group.GetGroupChunk(&pin_ctx, cid);
        } catch (const SegcoreError& e) {
            if (e.get_error_code() == ErrorCode::FollyCancel ||
                e.get_error_code() == ErrorCode::MemAllocateFailed) {
                throw;
            }
            // A reload after eviction may itself fail. Retry every still
            // active column of this group through the snapshot reader.
            for (auto* col : columns) {
                col->Fail();
            }
            return;
        }
        auto cold = pin_ctx.storage_usage.scanned_cold_bytes.exchange(0);
        auto total = pin_ctx.storage_usage.scanned_total_bytes.exchange(0);
        if (cold > 0) {
            milvus::monitor::internal_core_take_pin_reload.Increment();
        }
        if (ctx) {
            ctx->storage_usage.scanned_cold_bytes.fetch_add(cold);
            ctx->storage_usage.scanned_total_bytes.fetch_add(total);
        }
        size_t last = first;
        const auto end = group.GetNumRowsUntilChunk(cid + 1);
        while (last < offsets.size() && offsets[last] < end) {
            ++last;
        }
        std::optional<DirectFile> file;
        const ChunkMmapGuard* mapping = nullptr;
        bool any_success = false;
        for (auto* col : columns) {
            if (!col->field) {
                continue;
            }
            auto* chunk = pin.get()->GetChunkRaw(col->id);
            auto* guard = chunk ? chunk->MmapGuard() : nullptr;
            if (!guard || !guard->is_file_backed()) {
                col->field.reset();
                continue;
            }
            if (!file) {
                file.emplace(*guard);
                mapping = guard;
            } else if (guard != mapping) {
                col->Fail();
                continue;
            }
            auto array =
                ReadColumnChunk(*file,
                                *chunk,
                                *col->field,
                                std::span(rows).subspan(first, last - first),
                                ctx,
                                segment_id);
            if (!array) {
                col->Fail();
                continue;
            }
            col->chunks.push_back(std::move(array));
            any_success = true;
        }
        if (!any_success) {
            return;
        }
        first = last;
    }
}

}  // namespace

std::shared_ptr<arrow::Table>
ChunkedSegmentSealedImpl::TakeFromMmap(
    const PublishedSegmentState& snapshot,
    const std::vector<int64_t>& unique_offsets,
    const std::vector<std::string>& needed_columns,
    OpContext* op_ctx) const {
    std::vector<LocalColumn> columns;
    columns.reserve(needed_columns.size());
    std::unordered_map<const ChunkedColumnGroup*, std::vector<LocalColumn*>>
        groups;
    for (const auto& name : needed_columns) {
        auto id = snapshot.load_info->ResolveColumnFieldId(name);
        if (!snapshot.runtime->mmap_field_ids.count(id)) {
            continue;
        }
        const auto& meta = (*snapshot.schema)[id];
        auto it = snapshot.runtime->fields.find(id);
        if (!SupportsDirectTake(meta) || it == snapshot.runtime->fields.end()) {
            continue;
        }
        auto* proxy = dynamic_cast<ProxyChunkColumn*>(it->second.get());
        if (proxy) {
            columns.push_back(
                {id,
                 arrow::field(name, GetArrowDataType(meta), meta.is_nullable()),
                 {}});
            groups[&proxy->Group()].push_back(&columns.back());
        }
    }
    for (const auto& [group, fields] : groups) {
        ReadGroup(*group, fields, unique_offsets, op_ctx, id_);
    }
    arrow::FieldVector fields;
    std::vector<std::shared_ptr<arrow::ChunkedArray>> arrays;
    for (auto& col : columns) {
        if (col.field && !col.chunks.empty()) {
            fields.push_back(std::move(col.field));
            arrays.push_back(
                std::make_shared<arrow::ChunkedArray>(std::move(col.chunks)));
        }
    }
    if (fields.empty()) {
        return nullptr;
    }
    milvus::monitor::internal_core_take_columns_local.Increment(fields.size());
    milvus::monitor::internal_core_take_rows_local.Increment(
        fields.size() * unique_offsets.size());
    return arrow::Table::Make(arrow::schema(std::move(fields)),
                              std::move(arrays));
}

}  // namespace milvus::segcore
