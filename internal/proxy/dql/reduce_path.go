// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//	http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
package dql

import (
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/util/reduce"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// rowOverheadBytes covers what a row carries besides its columns: the INT64
// primary key with the score, element index and physical location of a Search
// hit, or with the timestamp and calc_distance column of a Query row.
const rowOverheadBytes = 40

// fitsOneChunk reports whether the complete result of any worker, at most rows
// rows of the columns fieldIDs, always fits a single Chunk. A worker builds its
// complete result before splitting it, so Proxy then retains the same message on
// both paths: Streaming Reduce saves no memory, and costs one stream per worker
// and sub-search without latency-weighted selection or hedging.
//
// The paths count maxOutputSize differently, so the result must fit that quota
// as well. Neither path can then reject it.
func fitsOneChunk(schema *schemapb.CollectionSchema, fieldIDs []int64, rows int64, chunkBytes int) bool {
	// External data was not validated against the schema.
	if rows <= 0 || typeutil.IsExternalCollection(schema) {
		return false
	}
	maxRowBytes := min(int64(chunkBytes), paramtable.Get().QuotaConfig.MaxOutputSize.GetAsInt64()) / rows
	rowBytes := int64(rowOverheadBytes)
	for id := range typeutil.NewSet(fieldIDs...) {
		if common.IsSystemField(id) {
			continue // Part of rowOverheadBytes.
		}
		fieldBytes := fixedFieldBytes(typeutil.FindFieldSchemaByID(schema, id))
		if fieldBytes == 0 {
			return false
		}
		rowBytes += fieldBytes
	}
	return rowBytes <= maxRowBytes
}

// fixedFieldBytes returns the payload of one value of field, as
// typeutil.CalcFieldDataPayloadSize counts it, plus its validity, or 0 if its
// type has no fixed width.
//
// max_length and max_capacity do not limit VARCHAR and ARRAY values here. They
// can be lowered while longer rows stay readable, and the schema does not tell:
// its version stays 0 if an older release lowered them, and starts at 0 again in
// a collection restored from a snapshot or a backup.
func fixedFieldBytes(field *schemapb.FieldSchema) int64 {
	var size int64
	switch dataType := field.GetDataType(); dataType {
	case schemapb.DataType_Bool, schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Float:
		size = 4 // Small integers are int32 in the payload.
	case schemapb.DataType_Int64, schemapb.DataType_Double, schemapb.DataType_Timestamptz:
		size = 8
	case schemapb.DataType_FloatVector, schemapb.DataType_Float16Vector, schemapb.DataType_BFloat16Vector,
		schemapb.DataType_Int8Vector, schemapb.DataType_BinaryVector:
		dim, err := typeutil.GetDim(field)
		if err != nil {
			return 0
		}
		size = int64(float64(dim) * typeutil.VectorTypeSize(dataType))
	}
	if size > 0 && field.GetNullable() {
		size++
	}
	return size
}

// resultFitsOneChunk sizes the first-stage result. Requery reads the remaining
// output fields later, for the final hits only. Groups always stream: the Batch
// reducers order equal candidates differently and leave group values out of the
// output quota.
func (t *SearchTask) resultFitsOneChunk(chunkBytes int) bool {
	pk, err := t.schema.GetPkField()
	if err != nil || t.GetGroupByFieldId() > 0 || len(t.GetGroupByFieldIds()) > 0 {
		return false
	}
	// The same columns as in the plan of every sub-search.
	fieldIDs := []int64{pk.GetFieldID()}
	if t.rerankMeta != nil {
		fieldIDs = append(fieldIDs, t.rerankMeta.GetInputFieldIDs()...)
	}
	if !t.needRequery {
		fieldIDs = append(fieldIDs, t.GetOutputFieldsId()...)
	}
	rows := t.GetNq() * t.GetTopk()
	if t.GetIsAdvanced() {
		// Batch sends all sub-searches to a worker in one message, which the
		// worker may not admit although it receives each of them alone. It also
		// returns all sub-results in one response.
		if proto.Size(t.SearchRequest) > chunkBytes {
			return false
		}
		rows = 0
		for _, sub := range t.GetSubReqs() {
			rows += sub.GetNq() * sub.GetTopk()
		}
	}
	return fitsOneChunk(t.schema.CollectionSchema, fieldIDs, rows, chunkBytes)
}

// resultFitsOneChunk leaves results without a limit on rows or on their width,
// such as grouped rows, matched element lists and QueryScan computed columns,
// on Streaming Reduce.
func (t *QueryTask) resultFitsOneChunk(chunkBytes int) bool {
	pk, err := t.schema.GetPkField()
	query := t.plan.GetQuery()
	if err != nil || query == nil || len(t.GetGroupByFieldIds()) > 0 || len(t.request.GetFunctionChains()) > 0 ||
		query.GetPredicates().GetElementFilterExpr() != nil {
		return false
	}
	// The plan also returns the sort keys and the calc_distance vector, which
	// the request may not output.
	fieldIDs := append([]int64{pk.GetFieldID()}, t.plan.GetOutputFieldIds()...)
	for _, key := range query.GetOrderByFields() {
		fieldIDs = append(fieldIDs, key.GetFieldId())
	}
	rows, keys := t.GetLimit(), query.GetPredicates().GetTermExpr()
	switch {
	case len(t.GetAggregates()) > 0:
		// One row of partial states, each a number or a value of its field. That
		// is less than one row of all these fields per state.
		fieldIDs, rows = nil, int64(len(t.GetAggregates()))
		for _, aggregate := range t.GetAggregates() {
			fieldIDs = append(fieldIDs, aggregate.GetFieldId())
		}
	case !reduce.ShouldUseInputLimit(reduce.ToReduceType(t.GetReduceType())):
		return false // The iterator keeps all rows that its segments return.
	case rows == typeutil.Unlimited && keys.GetColumnInfo().GetIsPrimaryKey():
		rows = int64(len(keys.GetValues())) // Lookup by primary keys.
	}
	return fitsOneChunk(t.schema.CollectionSchema, fieldIDs, rows, chunkBytes)
}
