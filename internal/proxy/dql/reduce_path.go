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
	"strconv"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/util/funcutil"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// rowOverheadBytes covers what a row carries besides its fields: the score,
// element index and physical location of a Search hit, or the timestamp and
// calc_distance column of a Query row.
const rowOverheadBytes = 32

// fitsOneChunk reports whether the complete result of any worker, at most rows
// rows of the primary key and fieldIDs, always fits a single Chunk. A worker
// builds its complete result before splitting it, so Proxy then retains the
// same message on both paths: Streaming Reduce saves no memory, and costs one
// stream per worker and sub-search without latency-weighted selection or hedging.
//
// The paths count maxOutputSize differently, so the result must fit that quota
// as well. Neither path can then reject it.
func fitsOneChunk(schema *schemapb.CollectionSchema, fieldIDs []int64, rows int64, chunkBytes int) bool {
	pk, err := typeutil.GetPrimaryFieldSchema(schema)
	// External data is not checked against the declared limits.
	if err != nil || rows <= 0 || typeutil.IsExternalCollection(schema) {
		return false
	}
	maxRowBytes := min(int64(chunkBytes), paramtable.Get().QuotaConfig.MaxOutputSize.GetAsInt64()) / rows
	pkBytes := maxFieldBytes(pk)
	rowBytes := pkBytes + rowOverheadBytes
	if pkBytes == 0 || rowBytes > maxRowBytes {
		return false
	}
	for id := range typeutil.NewSet(fieldIDs...) {
		if common.IsSystemField(id) {
			continue // Part of rowOverheadBytes.
		}
		fieldBytes := maxFieldBytes(typeutil.FindFieldSchemaByID(schema, id))
		rowBytes += fieldBytes
		if fieldBytes == 0 || rowBytes > maxRowBytes {
			return false
		}
	}
	return true
}

// maxFieldBytes returns the largest payload of one value of field, as
// typeutil.CalcFieldDataPayloadSize counts it, plus its validity. It returns 0
// if the schema does not limit the value. The estimates of typeutil are averages
// for several types, so they cannot decide this.
//
// Lowering max_length or max_capacity does not rewrite existing rows. A longer
// old row exceeds this size: the returned rows are still the same, but Batch
// then applies maxOutputSize in its own way.
func maxFieldBytes(field *schemapb.FieldSchema) int64 {
	declared := func(key string) int64 {
		value, _ := funcutil.TryGetAttrByKeyFromRepeatedKV(key, field.GetTypeParams())
		limit, err := strconv.ParseInt(value, 10, 32)
		if err != nil {
			return 0
		}
		return max(limit, 0)
	}
	var size int64
	switch field.GetDataType() {
	case schemapb.DataType_Bool, schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Float:
		size = 4 // Small integers are int32 in the payload.
	case schemapb.DataType_Int64, schemapb.DataType_Double, schemapb.DataType_Timestamptz:
		size = 8
	case schemapb.DataType_FloatVector:
		size = declared(common.DimKey) * 4
	case schemapb.DataType_Float16Vector, schemapb.DataType_BFloat16Vector:
		size = declared(common.DimKey) * 2
	case schemapb.DataType_Int8Vector:
		size = declared(common.DimKey)
	case schemapb.DataType_BinaryVector:
		size = declared(common.DimKey) / 8
	case schemapb.DataType_VarChar:
		if !field.GetAutoID() { // Keys of an autoID field skip the length check.
			size = declared(common.MaxLengthKey)
		}
	case schemapb.DataType_Array:
		size = declared(common.MaxCapacityKey) * maxArrayElementBytes(field.GetElementType(), declared(common.MaxLengthKey))
		if size > 0 {
			size += 3 * protoHeaderBytes // The row, its elements and their validity.
		}
	}
	if size > 0 && field.GetNullable() {
		size++
	}
	return size
}

// protoHeaderBytes is a one-byte tag and the longest varint length below 2 GiB.
const protoHeaderBytes = 6

// maxArrayElementBytes returns the largest encoded size of one ARRAY element and
// its validity, because an ARRAY row counts with its protobuf size, or 0 if the
// element has no limit.
func maxArrayElementBytes(elementType schemapb.DataType, maxLength int64) int64 {
	switch elementType {
	case schemapb.DataType_Bool:
		return 1 + 1
	case schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64:
		return 10 + 1 // The varint of a negative number.
	case schemapb.DataType_Float:
		return 4 + 1
	case schemapb.DataType_Double:
		return 8 + 1
	case schemapb.DataType_VarChar:
		if maxLength > 0 {
			return maxLength + protoHeaderBytes + 1
		}
	}
	return 0
}

// resultFitsOneChunk sizes the first-stage result. Requery reads the remaining
// output fields later, for the final hits only. Groups always stream: the Batch
// reducers order equal candidates differently and leave group values out of the
// output quota.
func (t *SearchTask) resultFitsOneChunk(chunkBytes int) bool {
	if t.GetGroupByFieldId() > 0 || len(t.GetGroupByFieldIds()) > 0 {
		return false
	}
	var fieldIDs []int64
	if t.rerankMeta != nil {
		fieldIDs = append(fieldIDs, t.rerankMeta.GetInputFieldIDs()...)
	}
	if !t.needRequery {
		pk, err := t.schema.GetPkField()
		if err != nil {
			return false
		}
		// The plan also returns the primary key as a column.
		fieldIDs = append(append(fieldIDs, t.GetOutputFieldsId()...), pk.GetFieldID())
	}
	rows := t.GetNq() * t.GetTopk()
	if t.GetIsAdvanced() {
		// Batch returns all sub-results of a worker in one response.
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
	predicates := t.plan.GetQuery().GetPredicates()
	if len(t.GetGroupByFieldIds()) > 0 || len(t.request.GetFunctionChains()) > 0 || predicates.GetElementFilterExpr() != nil {
		return false
	}
	fieldIDs, rows := t.GetOutputFieldsId(), t.GetLimit()
	keys := predicates.GetTermExpr()
	switch {
	case len(t.GetAggregates()) > 0:
		// One row of partial states, each a number or a value of its field. That
		// is less than one row of all these fields per state.
		fieldIDs, rows = nil, int64(len(t.GetAggregates()))
		for _, aggregate := range t.GetAggregates() {
			fieldIDs = append(fieldIDs, aggregate.GetFieldId())
		}
	case rows == typeutil.Unlimited && keys.GetColumnInfo().GetIsPrimaryKey():
		rows = int64(len(keys.GetValues())) // Lookup by primary keys.
	}
	return fitsOneChunk(t.schema.CollectionSchema, fieldIDs, rows, chunkBytes)
}
