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

#pragma once

#include <chrono>

#include "prometheus/histogram.h"

// Resolve the labeled histogram once per function. A lookup takes the lock of
// the whole family and copies the bucket boundaries.
#define SCOPE_CGO_CALL_METRIC()                           \
    static auto& _scope_histogram =                       \
        ::milvus::monitor::GetCgoCallHistogram(__func__); \
    ::milvus::monitor::FuncScopeMetric _scope_metric(__func__, _scope_histogram)

namespace milvus::monitor {

prometheus::Histogram&
GetCgoCallHistogram(const char* func);

class FuncScopeMetric {
 public:
    FuncScopeMetric(const char* func, prometheus::Histogram& histogram);

    ~FuncScopeMetric();

 private:
    const char* func_;
    prometheus::Histogram& histogram_;
    std::chrono::high_resolution_clock::time_point start_;
};

}  // namespace milvus::monitor