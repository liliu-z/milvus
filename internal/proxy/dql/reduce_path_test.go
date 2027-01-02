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
	"context"
	"fmt"
	"math"
	"math/rand"
	"slices"
	"strconv"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/milvuspb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal"
	queryreducestream "github.com/milvus-io/milvus/internal/util/queryutil/reduce_stream"
	"github.com/milvus-io/milvus/internal/util/reduce"
	searchreducestream "github.com/milvus-io/milvus/internal/util/searchutil/reduce_stream"
	"github.com/milvus-io/milvus/internal/views/queryclient"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/commonpbutil"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

func pathParams(kvs ...any) (params []*commonpb.KeyValuePair) {
	for i := 0; i < len(kvs); i += 2 {
		params = append(params, &commonpb.KeyValuePair{Key: kvs[i].(string), Value: strconv.Itoa(kvs[i+1].(int))})
	}
	return params
}

// TestMaxFieldBytes compares the limit with the payload size of the largest
// value that each field accepts.
func TestMaxFieldBytes(t *testing.T) {
	const capacity, length = 5, 300
	scalars := func(data *schemapb.ScalarField) *schemapb.FieldData {
		return &schemapb.FieldData{Field: &schemapb.FieldData_Scalars{Scalars: data}}
	}
	ints := func(rows int) *schemapb.ScalarField {
		return &schemapb.ScalarField{Data: &schemapb.ScalarField_IntData{IntData: &schemapb.IntArray{Data: slices.Repeat([]int32{math.MinInt32}, rows)}}}
	}
	longs := func(rows int) *schemapb.ScalarField {
		return &schemapb.ScalarField{Data: &schemapb.ScalarField_LongData{LongData: &schemapb.LongArray{Data: slices.Repeat([]int64{math.MinInt64}, rows)}}}
	}
	bools := func(rows int) *schemapb.ScalarField {
		return &schemapb.ScalarField{Data: &schemapb.ScalarField_BoolData{BoolData: &schemapb.BoolArray{Data: make([]bool, rows)}}}
	}
	floats := func(rows int) *schemapb.ScalarField {
		return &schemapb.ScalarField{Data: &schemapb.ScalarField_FloatData{FloatData: &schemapb.FloatArray{Data: make([]float32, rows)}}}
	}
	doubles := func(rows int) *schemapb.ScalarField {
		return &schemapb.ScalarField{Data: &schemapb.ScalarField_DoubleData{DoubleData: &schemapb.DoubleArray{Data: make([]float64, rows)}}}
	}
	timestamps := func(rows int) *schemapb.ScalarField {
		return &schemapb.ScalarField{Data: &schemapb.ScalarField_TimestamptzData{TimestamptzData: &schemapb.TimestamptzArray{Data: make([]int64, rows)}}}
	}
	strs := func(rows int) *schemapb.ScalarField {
		return &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: &schemapb.StringArray{Data: slices.Repeat([]string{strings.Repeat("x", length)}, rows)}}}
	}
	vector := func(data *schemapb.VectorField) *schemapb.FieldData {
		data.Dim = 16
		return &schemapb.FieldData{Field: &schemapb.FieldData_Vectors{Vectors: data}}
	}
	for _, tc := range []struct {
		dataType schemapb.DataType
		largest  *schemapb.FieldData
		exact    bool
	}{
		{schemapb.DataType_Bool, scalars(bools(1)), false},
		{schemapb.DataType_Int8, scalars(ints(1)), true},
		{schemapb.DataType_Int16, scalars(ints(1)), true},
		{schemapb.DataType_Int32, scalars(ints(1)), true},
		{schemapb.DataType_Int64, scalars(longs(1)), true},
		{schemapb.DataType_Float, scalars(floats(1)), true},
		{schemapb.DataType_Double, scalars(doubles(1)), true},
		{schemapb.DataType_Timestamptz, scalars(timestamps(1)), true},
		{schemapb.DataType_VarChar, scalars(strs(1)), true},
		{schemapb.DataType_FloatVector, vector(&schemapb.VectorField{Data: &schemapb.VectorField_FloatVector{FloatVector: &schemapb.FloatArray{Data: make([]float32, 16)}}}), true},
		{schemapb.DataType_BinaryVector, vector(&schemapb.VectorField{Data: &schemapb.VectorField_BinaryVector{BinaryVector: make([]byte, 2)}}), true},
		{schemapb.DataType_Float16Vector, vector(&schemapb.VectorField{Data: &schemapb.VectorField_Float16Vector{Float16Vector: make([]byte, 32)}}), true},
		{schemapb.DataType_BFloat16Vector, vector(&schemapb.VectorField{Data: &schemapb.VectorField_Bfloat16Vector{Bfloat16Vector: make([]byte, 32)}}), true},
		{schemapb.DataType_Int8Vector, vector(&schemapb.VectorField{Data: &schemapb.VectorField_Int8Vector{Int8Vector: make([]byte, 16)}}), true},
	} {
		tc.largest.Type = tc.dataType
		payload := typeutil.CalcFieldDataPayloadSize(tc.largest)
		require.Positive(t, payload, tc.dataType)
		field := &schemapb.FieldSchema{DataType: tc.dataType, TypeParams: pathParams(common.DimKey, 16, common.MaxLengthKey, length)}
		if tc.exact {
			require.Equal(t, payload, maxFieldBytes(field), tc.dataType)
		} else {
			require.LessOrEqual(t, payload, maxFieldBytes(field), tc.dataType)
		}
		notNull := maxFieldBytes(field)
		field.Nullable = true
		require.Equal(t, notNull+1, maxFieldBytes(field), tc.dataType)
	}
	for elementType, element := range map[schemapb.DataType]func(int) *schemapb.ScalarField{
		schemapb.DataType_Bool: bools, schemapb.DataType_Int8: ints, schemapb.DataType_Int16: ints, schemapb.DataType_Int32: ints,
		schemapb.DataType_Int64: longs, schemapb.DataType_Float: floats, schemapb.DataType_Double: doubles, schemapb.DataType_VarChar: strs,
	} {
		row := element(capacity)
		typeutil.SetArrayElementValidData(row, slices.Repeat([]bool{true}, capacity))
		largest := scalars(&schemapb.ScalarField{Data: &schemapb.ScalarField_ArrayData{ArrayData: &schemapb.ArrayArray{Data: []*schemapb.ScalarField{row}, ElementType: elementType}}})
		largest.Type = schemapb.DataType_Array
		field := &schemapb.FieldSchema{DataType: schemapb.DataType_Array, ElementType: elementType, TypeParams: pathParams(common.MaxCapacityKey, capacity, common.MaxLengthKey, length)}
		payload := typeutil.CalcFieldDataPayloadSize(largest)
		require.Positive(t, payload, elementType)
		require.LessOrEqual(t, payload, maxFieldBytes(field), elementType)
	}

	for _, field := range []*schemapb.FieldSchema{
		nil,
		{DataType: schemapb.DataType_JSON},
		{DataType: schemapb.DataType_Geometry},
		{DataType: schemapb.DataType_Text, TypeParams: pathParams(common.MaxLengthKey, length)},
		{DataType: schemapb.DataType_SparseFloatVector},
		{DataType: schemapb.DataType_ArrayOfVector, ElementType: schemapb.DataType_FloatVector, TypeParams: pathParams(common.DimKey, 16, common.MaxCapacityKey, capacity)},
		{DataType: schemapb.DataType_VarChar},
		{DataType: schemapb.DataType_VarChar, AutoID: true, TypeParams: pathParams(common.MaxLengthKey, length)},
		{DataType: schemapb.DataType_FloatVector},
		{DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Int64},
		{DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_VarChar, TypeParams: pathParams(common.MaxCapacityKey, capacity)},
		{DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_JSON, TypeParams: pathParams(common.MaxCapacityKey, capacity)},
		{DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Array, TypeParams: pathParams(common.MaxCapacityKey, capacity)},
	} {
		require.Zero(t, maxFieldBytes(field), field)
	}
}

func TestFitsOneChunk(t *testing.T) {
	schema := &schemapb.CollectionSchema{
		Fields: []*schemapb.FieldSchema{
			{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
			{FieldID: 101, Name: "varchar", DataType: schemapb.DataType_VarChar, TypeParams: pathParams(common.MaxLengthKey, 65535)},
			{FieldID: 102, Name: "vector", DataType: schemapb.DataType_FloatVector, TypeParams: pathParams(common.DimKey, 768)},
			{FieldID: 103, Name: "$meta", DataType: schemapb.DataType_JSON, IsDynamic: true},
		},
		StructArrayFields: []*schemapb.StructArrayFieldSchema{{FieldID: 105, Name: "chunks", Fields: []*schemapb.FieldSchema{
			{FieldID: 106, Name: "chunks[page]", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_Float, TypeParams: pathParams(common.MaxCapacityKey, 100)},
		}}},
	}
	const chunk = 256 * 1024
	for _, tc := range []struct {
		name   string
		fields []int64
		rows   int64
		want   bool
	}{
		{"primary key only", nil, chunk / 40, true},
		{"primary key beyond a chunk", nil, chunk/40 + 1, false},
		{"widest VARCHAR", []int64{101}, 3, true},
		{"more widest VARCHAR", []int64{101}, 4, false},
		{"vectors", []int64{102}, 84, true},
		{"more vectors", []int64{102}, 85, false},
		{"struct sub-field", []int64{106}, chunk / (40 + 518), true},
		{"more struct sub-field rows", []int64{106}, chunk/(40+518) + 1, false},
		{"repeated field", []int64{102, 102, 102}, 84, true},
		{"dynamic field", []int64{103}, 1, false},
		{"unknown field", []int64{104}, 1, false},
		{"system field", []int64{common.TimeStampField}, 10, true},
		{"unlimited", nil, typeutil.Unlimited, false},
		{"unknown rows", nil, 0, false},
		{"more rows than bytes", nil, math.MaxInt64, false},
	} {
		require.Equal(t, tc.want, fitsOneChunk(schema, tc.fields, tc.rows, chunk), tc.name)
	}
	require.False(t, fitsOneChunk(&schemapb.CollectionSchema{}, nil, 1, chunk), "no primary key")

	quota := &paramtable.Get().QuotaConfig.MaxOutputSize
	defer func() { require.NoError(t, paramtable.Get().Reset(quota.Key)) }()
	require.NoError(t, paramtable.Get().Save(quota.Key, "400"))
	require.True(t, fitsOneChunk(schema, nil, 10, chunk))
	require.False(t, fitsOneChunk(schema, nil, 11, chunk), "the output quota may reject it")

	external := proto.CloneOf(schema)
	external.Fields[1].ExternalField = "source"
	require.False(t, fitsOneChunk(external, nil, 1, chunk), "declared limits are not enforced")
}

func TestResultFitsOneChunk(t *testing.T) {
	schema := mustNewSchemaInfo(pathSchema())
	const key, label = 8 + rowOverheadBytes, 64 + 1
	search := func(edit func(*SearchTask)) bool {
		task := &SearchTask{schema: schema, SearchRequest: &internalpb.SearchRequest{Nq: 2, Topk: 10, GroupByFieldId: -1, GroupSize: 1, OutputFieldsId: []int64{102}}}
		edit(task)
		return task.resultFitsOneChunk(2 * 10 * (key + 8 + label))
	}
	subs := func(n int) []*internalpb.SubSearchRequest {
		return slices.Repeat([]*internalpb.SubSearchRequest{{Nq: 1, Topk: 10, GroupSize: 1}}, n)
	}
	require.True(t, search(func(*SearchTask) {}))
	require.False(t, search(func(task *SearchTask) { task.Nq++ }))
	require.False(t, search(func(task *SearchTask) { task.Topk++ }))
	require.False(t, search(func(task *SearchTask) { task.OutputFieldsId = append(task.OutputFieldsId, 101) }))
	require.True(t, search(func(task *SearchTask) { task.OutputFieldsId = append(task.OutputFieldsId, 100) }), "the key column counts once")
	require.True(t, search(func(task *SearchTask) { task.OutputFieldsId, task.needRequery = []int64{101, 102}, true }))
	require.False(t, search(func(task *SearchTask) { task.rerankMeta = &funcScoreRerankMeta{inputFieldIDs: []int64{101}} }))
	require.True(t, search(func(task *SearchTask) { task.IsAdvanced, task.SubReqs = true, subs(2) }))
	require.False(t, search(func(task *SearchTask) { task.IsAdvanced, task.SubReqs = true, subs(3) }), "one worker returns all sub-results together")
	for _, hybrid := range []bool{false, true} {
		require.False(t, search(func(task *SearchTask) {
			task.Nq, task.GroupByFieldId, task.IsAdvanced, task.SubReqs = 1, 101, hybrid, subs(1)
		}))
		require.False(t, search(func(task *SearchTask) {
			task.Nq, task.GroupByFieldIds, task.IsAdvanced, task.SubReqs = 1, []int64{101}, hybrid, subs(1)
		}))
	}

	query := func(edit func(*QueryTask)) bool {
		task := &QueryTask{schema: schema, RetrieveRequest: &internalpb.RetrieveRequest{Limit: 10, OutputFieldsId: []int64{102, common.TimeStampField}}}
		edit(task)
		return task.resultFitsOneChunk(10 * (key + label))
	}
	aggregates := func(op planpb.AggregateOp, field int64, n int) []*planpb.Aggregate {
		return slices.Repeat([]*planpb.Aggregate{{Op: op, FieldId: field}}, n)
	}
	require.True(t, query(func(*QueryTask) {}))
	require.False(t, query(func(task *QueryTask) { task.Limit++ }))
	require.False(t, query(func(task *QueryTask) { task.Limit = typeutil.Unlimited }))
	require.True(t, query(func(task *QueryTask) { task.Limit, task.plan = typeutil.Unlimited, pathKeysPlan(10, true) }))
	require.False(t, query(func(task *QueryTask) { task.Limit, task.plan = typeutil.Unlimited, pathKeysPlan(11, true) }))
	require.False(t, query(func(task *QueryTask) { task.Limit, task.plan = typeutil.Unlimited, pathKeysPlan(10, false) }))
	require.True(t, query(func(task *QueryTask) {
		task.Limit, task.Aggregates = typeutil.Unlimited, aggregates(planpb.AggregateOp_count, 0, 1)
	}))
	require.True(t, query(func(task *QueryTask) { task.Aggregates = aggregates(planpb.AggregateOp_max, 102, 10) }))
	require.False(t, query(func(task *QueryTask) { task.Aggregates = aggregates(planpb.AggregateOp_max, 102, 11) }))
	require.False(t, query(func(task *QueryTask) {
		task.Aggregates, task.GroupByFieldIds = aggregates(planpb.AggregateOp_count, 0, 1), []int64{101}
	}))
	require.False(t, query(func(task *QueryTask) {
		task.request = &milvuspb.QueryRequest{FunctionChains: []*schemapb.FunctionChain{{}}}
	}), "computed columns have no limit")
	require.False(t, query(func(task *QueryTask) {
		task.plan = pathKeysPlan(1, true)
		task.plan.GetQuery().Predicates = &planpb.Expr{Expr: &planpb.Expr_ElementFilterExpr{ElementFilterExpr: &planpb.ElementFilterExpr{}}}
	}), "the limit counts elements, and each row lists its matches")
}

func pathSchema() *schemapb.CollectionSchema {
	return &schemapb.CollectionSchema{Fields: []*schemapb.FieldSchema{
		{FieldID: 100, Name: "pk", DataType: schemapb.DataType_Int64, IsPrimaryKey: true},
		{FieldID: 101, Name: "rank", DataType: schemapb.DataType_Int64},
		{FieldID: 102, Name: "label", DataType: schemapb.DataType_VarChar, Nullable: true, TypeParams: pathParams(common.MaxLengthKey, 64)},
		{FieldID: 103, Name: "body", DataType: schemapb.DataType_VarChar, TypeParams: pathParams(common.MaxLengthKey, 2048)},
		{
			FieldID: 104, Name: "tags", DataType: schemapb.DataType_Array, ElementType: schemapb.DataType_VarChar, Nullable: true,
			TypeParams: pathParams(common.MaxLengthKey, 32, common.MaxCapacityKey, 8),
		},
	}}
}

// pathKeysPlan filters by n values, which only bound the rows of a primary key.
func pathKeysPlan(n int, primaryKey bool) *planpb.PlanNode {
	return &planpb.PlanNode{Node: &planpb.PlanNode_Query{Query: &planpb.QueryPlanNode{Predicates: &planpb.Expr{Expr: &planpb.Expr_TermExpr{
		TermExpr: &planpb.TermExpr{ColumnInfo: &planpb.ColumnInfo{IsPrimaryKey: primaryKey}, Values: make([]*planpb.GenericValue, n)},
	}}}}}
}

// pathWorkers serves complete worker results over either worker RPC, the way
// viewquery does: batch returns the result, a stream splits that same result.
type pathWorkers struct {
	queryclient.QueryPlanClient
	queryclient.ViewQueryServiceClient
	nodes           int64
	searches        map[string][]*internalpb.SearchResults // by vchannel, node and sub-search field
	queries         map[string]*internalpb.RetrieveResults // by vchannel and node
	batch, streamed atomic.Int32
}

var pathChannels = []string{"path-dml_0_1v0", "path-dml_1_1v1"}

// newPathClient uses the default replica selection of the Proxy.
func newPathClient(workers *pathWorkers, service queryclient.ViewQueryServiceClient) queryclient.Client {
	return queryclient.NewLegacyViewQueryClient(queryclient.ViewQueryClientConfig{
		ReplicaSelection: func() queryclient.ReplicaSelectionConfig {
			return queryclient.ReplicaSelectionConfig{LatencyWeighted: true, HedgeEnabled: true, HedgeMinDelay: 200 * time.Millisecond}
		},
	}, workers, service, workers)
}

func (*pathWorkers) ResolveVChannels(context.Context, int64) ([]string, error) {
	return pathChannels, nil
}

type pathSubscription struct{ qviews.ReplicaSnapshot }

func (s pathSubscription) Snapshot() qviews.ReplicaSnapshot { return s.ReplicaSnapshot }
func (pathSubscription) Close() error                       { return nil }

func (*pathWorkers) SubscribeReplicas(_ string, handler wal.ReplicaWatchHandler) (wal.ReplicaWatchSubscription, error) {
	sub := pathSubscription{qviews.ReplicaSnapshot{Valid: true, Replicas: []qviews.Replica{{ReplicaID: 1}}}}
	handler(sub.Snapshot())
	return sub, nil
}

func (w *pathWorkers) GetQueryPlan(_ context.Context, shard qviews.ShardID, req *viewpb.GetQueryPlanRequest) (*viewpb.GetQueryPlanResponse, error) {
	ts := uint64(100 + slices.Index(pathChannels, shard.VChannel))
	plan := &viewpb.QueryPlan{
		ShardId: shard.IntoProto(), Version: &viewpb.QueryViewVersion{QueryVersion: 1},
		Mvcc: &viewpb.QueryPlanMVCC{GrowingTimetick: ts, TransformingTimetick: ts},
	}
	if search := req.GetLegacySearchRequest(); search != nil {
		plan.Request = &viewpb.QueryPlan_LegacySearchRequest{LegacySearchRequest: proto.CloneOf(search)}
	} else {
		plan.Request = &viewpb.QueryPlan_LegacyRetrieveRequest{LegacyRetrieveRequest: proto.CloneOf(req.GetLegacyRetrieveRequest())}
	}
	for node := int64(0); node < w.nodes; node++ {
		plan.WorkNodes = append(plan.WorkNodes, &viewpb.QueryPlanWorkNode{Node: &viewpb.QueryPlanWorkNode_QueryNode{QueryNode: &viewpb.QueryWorkNode{NodeId: node}}})
	}
	return &viewpb.GetQueryPlanResponse{Primary: &viewpb.PlannedQuery{Plan: plan}}, nil
}

func pathWorkerKey(vchannel string, node int64) string { return fmt.Sprintf("%s/%d", vchannel, node) }

func (w *pathWorkers) SearchOnView(_ context.Context, node qviews.WorkNode, req *viewpb.SearchOnViewRequest) (*viewpb.SearchOnViewResponse, error) {
	w.batch.Add(1)
	results := w.searches[pathWorkerKey(req.GetShardId().GetVchannel(), node.(qviews.QueryNode).ID)]
	if !req.GetLegacyReq().GetIsAdvanced() {
		return &viewpb.SearchOnViewResponse{LegacyResults: proto.CloneOf(results[0])}, nil
	}
	hybrid := proto.CloneOf(results[0])
	hybrid.ResultData, hybrid.IsAdvanced = nil, true
	for i, result := range results {
		hybrid.SubResults = append(hybrid.SubResults, &internalpb.SubSearchResults{
			ReqIndex: int64(i), MetricType: result.GetMetricType(), NumQueries: result.GetNumQueries(), TopK: result.GetTopK(),
			ResultData: proto.CloneOf(result.GetResultData()),
		})
	}
	return &viewpb.SearchOnViewResponse{LegacyResults: hybrid}, nil
}

func (w *pathWorkers) SearchOnViewStream(_ context.Context, node qviews.WorkNode, req *viewpb.SearchOnViewRequest) (reduce.ReduceStream[*internalpb.SearchResults], error) {
	w.streamed.Add(1)
	stream := &fakeLegacySearchStream{}
	result := w.searches[pathWorkerKey(req.GetShardId().GetVchannel(), node.(qviews.QueryNode).ID)][req.GetLegacyReq().GetFieldId()]
	err := searchreducestream.SplitSearchResult(proto.CloneOf(result), int(req.GetStreamChunkBytes()), func(chunk *internalpb.SearchResults) error {
		stream.recv = append(stream.recv, fakeLegacySearchRecv{chunk: proto.CloneOf(chunk)})
		return nil
	})
	return stream, err
}

func (w *pathWorkers) QueryOnView(_ context.Context, node qviews.WorkNode, req *viewpb.QueryOnViewRequest) (*viewpb.QueryOnViewResponse, error) {
	w.batch.Add(1)
	result := w.queries[pathWorkerKey(req.GetShardId().GetVchannel(), node.(qviews.QueryNode).ID)]
	return &viewpb.QueryOnViewResponse{LegacyResults: proto.CloneOf(result)}, nil
}

func (w *pathWorkers) QueryOnViewStream(_ context.Context, node qviews.WorkNode, req *viewpb.QueryOnViewRequest) (reduce.ReduceStream[*internalpb.RetrieveResults], error) {
	w.streamed.Add(1)
	stream := &fakeLegacyQueryStream{}
	result := w.queries[pathWorkerKey(req.GetShardId().GetVchannel(), node.(qviews.QueryNode).ID)]
	err := queryreducestream.SplitRetrieveResult(proto.CloneOf(result), int(req.GetStreamChunkBytes()), func(chunk *internalpb.RetrieveResults) error {
		stream.recv = append(stream.recv, fakeLegacyQueryRecv{chunk: proto.CloneOf(chunk)})
		return nil
	})
	return stream, err
}

// pathRows returns distinct primary keys of one shard. Workers of a shard draw
// from the same small range, so they often return versions of the same row.
func pathRows(rng *rand.Rand, shard int, limit int64) []int64 {
	if rng.Intn(4) == 0 {
		return nil
	}
	rows := rng.Perm(40)[:1+rng.Intn(int(limit))]
	ids := make([]int64, len(rows))
	for i, row := range rows {
		ids[i] = int64(row*len(pathChannels) + shard)
	}
	return ids
}

func pathFields(ids []int64) []*schemapb.FieldData {
	rank := &schemapb.LongArray{}
	label := &schemapb.StringArray{}
	pk := &schemapb.LongArray{Data: slices.Clone(ids)}
	var valid []bool
	for _, id := range ids {
		rank.Data = append(rank.Data, id%7)
		valid = append(valid, id%5 != 0)
		if id%5 == 0 {
			label.Data = append(label.Data, "")
		} else {
			label.Data = append(label.Data, fmt.Sprintf("label-%d", id))
		}
	}
	long := func(field int64, data *schemapb.LongArray) *schemapb.FieldData {
		return &schemapb.FieldData{FieldId: field, Type: schemapb.DataType_Int64, Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_LongData{LongData: data}}}}
	}
	return []*schemapb.FieldData{long(100, pk), long(101, rank), {
		FieldId: 102, Type: schemapb.DataType_VarChar, ValidData: valid,
		Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: label}}},
	}}
}

// pathWideFields returns the columns that pathFields leaves out of the benchmark.
func pathWideFields(ids []int64) []*schemapb.FieldData {
	body, tags := &schemapb.StringArray{}, &schemapb.ArrayArray{ElementType: schemapb.DataType_VarChar}
	var valid []bool
	for _, id := range ids {
		body.Data = append(body.Data, strings.Repeat(string(rune('a'+id%26)), int(id%5)*512))
		row := &schemapb.StringArray{}
		if id%3 != 0 {
			row.Data = slices.Repeat([]string{fmt.Sprintf("tag-%d", id)}, int(id%9))
		}
		valid = append(valid, id%3 != 0)
		tags.Data = append(tags.Data, &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: row}})
	}
	return []*schemapb.FieldData{{
		FieldId: 103, Type: schemapb.DataType_VarChar,
		Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: body}}},
	}, {
		FieldId: 104, Type: schemapb.DataType_Array, ValidData: valid,
		Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_ArrayData{ArrayData: tags}}},
	}}
}

// pathSearchResult gives the rows of each query random scores.
func pathSearchResult(rng *rand.Rand, rows [][]int64, topK int64, metric string) *internalpb.SearchResults {
	nq := int64(len(rows))
	data := &schemapb.SearchResultData{NumQueries: nq, TopK: topK, Ids: &schemapb.IDs{}}
	var all []int64
	for _, ids := range rows {
		scores := make(map[int64]float32, len(ids))
		for _, id := range ids {
			scores[id] = -float32(rng.Intn(6)) / 8 // Coarse scores produce ties.
			if scores[id] == -5.0/8 {
				scores[id] = -math.MaxFloat32 // An overflowed distance.
			}
		}
		slices.SortFunc(ids, func(a, b int64) int {
			if scores[a] != scores[b] {
				if scores[a] > scores[b] {
					return -1
				}
				return 1
			}
			return int(a - b)
		})
		for _, id := range ids {
			typeutil.AppendPKs(data.Ids, id)
			data.Scores = append(data.Scores, scores[id])
		}
		data.Topks = append(data.Topks, int64(len(ids)))
		all = append(all, ids...)
	}
	data.FieldsData = pathFields(all)
	return &internalpb.SearchResults{
		Status: merr.Success(), MetricType: metric, NumQueries: nq, TopK: topK, ResultData: data,
		ScannedRemoteBytes: rng.Int63n(100), ScannedTotalBytes: rng.Int63n(100), FeatureBits: uint64(1) << rng.Intn(8),
		CostAggregation: &internalpb.CostAggregation{TotalRelatedDataSize: rng.Int63n(100)},
	}
}

func pathQueryResult(ids []int64, timestamp int64) *internalpb.RetrieveResults {
	result := &internalpb.RetrieveResults{Status: merr.Success(), AllRetrieveCount: int64(len(ids))}
	if len(ids) == 0 {
		return result
	}
	result.Ids = &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: ids}}}
	result.FieldsData = append(pathFields(ids), &schemapb.FieldData{
		FieldId: common.TimeStampField, Type: schemapb.DataType_Int64,
		Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_LongData{
			LongData: &schemapb.LongArray{Data: slices.Repeat([]int64{timestamp}, len(ids))},
		}}},
	})
	return result
}

// pathOutput is everything a request reports about its result.
type pathOutput struct {
	code     int32
	response proto.Message
	metadata []any
}

// runPathModes runs one request with Batch, with Streaming Reduce split into
// tiny Chunks, and with the default configuration. routed says whether the
// default selected Batch.
func runPathModes(t *testing.T, workers *pathWorkers, run func(queryclient.Client) pathOutput) (batch, stream, output pathOutput, routed bool) {
	t.Helper()
	params := paramtable.Get()
	cfg := &params.ProxyCfg
	client := newPathClient(workers, workers)
	defer client.Close()
	defer func() {
		require.NoError(t, params.Reset(cfg.EnableReduceStream.Key))
		require.NoError(t, params.Reset(cfg.ReduceStreamChunkBytes.Key))
	}()
	mode := func(enabled, chunkBytes string) (pathOutput, bool) {
		require.NoError(t, params.Save(cfg.EnableReduceStream.Key, enabled))
		require.NoError(t, params.Save(cfg.ReduceStreamChunkBytes.Key, chunkBytes))
		workers.batch.Store(0)
		workers.streamed.Store(0)
		output := run(client)
		require.NotEqual(t, workers.batch.Load() > 0, workers.streamed.Load() > 0)
		return output, workers.batch.Load() > 0
	}
	batch, usesBatch := mode("false", "262144")
	require.True(t, usesBatch)
	stream, usesBatch = mode("true", "32") // Less than one key with its overhead.
	require.False(t, usesBatch)
	output, routed = mode("true", "262144")
	return batch, stream, output, routed
}

func requireSamePathOutput(t *testing.T, want, got pathOutput) {
	t.Helper()
	require.Equal(t, want.code, got.code)
	require.True(t, proto.Equal(want.response, got.response), "want=%v\ngot=%v", want.response, got.response)
	require.Equal(t, want.metadata, got.metadata)
}

// savePathQuota lowers the output quota for one test.
func savePathQuota(t *testing.T, quota int64) {
	t.Helper()
	item := &paramtable.Get().QuotaConfig.MaxOutputSize
	require.NoError(t, paramtable.Get().Save(item.Key, strconv.FormatInt(quota, 10)))
	t.Cleanup(func() { require.NoError(t, paramtable.Get().Reset(item.Key)) })
}

// pathSearchTask completes request with what PreExecute derives from it.
func pathSearchTask(ctx context.Context, schema *schemaInfo, client queryclient.Client, request *internalpb.SearchRequest, limit, offset int64, outputs ...string) *SearchTask {
	task := &SearchTask{
		ctx: ctx, schema: schema, viewQueryClient: client, SearchRequest: proto.CloneOf(request),
		request:          &milvuspb.SearchRequest{},
		userOutputFields: outputs, translatedOutputFields: outputs,
	}
	task.Base = commonpbutil.NewMsgBase()
	for range max(1, len(request.GetSubReqs())) {
		task.queryInfos = append(task.queryInfos, &planpb.QueryInfo{
			Topk: request.GetTopk(), RoundDecimal: -1, GroupByFieldId: request.GetGroupByFieldId(), GroupByFieldIds: request.GetGroupByFieldIds(), GroupSize: request.GetGroupSize(),
		})
	}
	if request.GetIsAdvanced() {
		task.rankParams = &rankParams{limit: limit, offset: offset, roundDecimal: -1, groupByFieldIds: request.GetGroupByFieldIds(), groupSize: request.GetGroupSize()}
		task.rerankMeta = newRerankMetaFromLegacy(nil)
	}
	return task
}

func runPathSearch(task *SearchTask) pathOutput {
	if err := task.Execute(task.ctx); err != nil {
		return pathOutput{code: merr.Code(err)}
	}
	if err := task.PostExecute(task.ctx); err != nil {
		return pathOutput{code: merr.Code(err)}
	}
	return pathOutput{response: task.result, metadata: []any{task.queryChannelsTs, task.storageCost, task.relatedDataSize}}
}

func runPathQuery(task *QueryTask) pathOutput {
	if err := task.Execute(task.ctx); err != nil {
		return pathOutput{code: merr.Code(err)}
	}
	if err := task.PostExecute(task.ctx); err != nil {
		return pathOutput{code: merr.Code(err)}
	}
	return pathOutput{response: task.result, metadata: []any{task.allQueryCnt, task.storageCost}}
}

// TestSmallSearchMatchesStreaming compares complete responses and metadata of
// the same worker results on both paths.
func TestSmallSearchMatchesStreaming(t *testing.T) {
	outputs := []string{"rank", "label", "body", "tags"}
	for _, hybrid := range []bool{false, true} {
		for seed := int64(0); seed < 100; seed++ {
			t.Run(fmt.Sprintf("hybrid=%t/%d", hybrid, seed), func(t *testing.T) {
				rng := rand.New(rand.NewSource(seed))
				nq, topK := 1+rng.Int63n(3), 1+rng.Int63n(8)
				offset := rng.Int63n(topK)
				metrics := []string{"IP", "L2", "COSINE"}
				metric := metrics[rng.Intn(3)]
				elements := !hybrid && rng.Intn(3) == 0
				subs := 1
				if hybrid {
					subs = 2 + rng.Intn(2)
				}
				request := &internalpb.SearchRequest{Nq: nq, Topk: topK, Offset: offset, MetricType: metric, OutputFieldsId: []int64{101, 102, 103, 104}}
				if hybrid {
					request.IsAdvanced, request.Topk, request.Offset, request.MetricType = true, 0, 0, ""
					for i := 0; i < subs; i++ {
						request.SubReqs = append(request.SubReqs, &internalpb.SubSearchRequest{Nq: nq, Topk: 1 + rng.Int63n(8), MetricType: metrics[rng.Intn(3)], FieldId: int64(i)})
					}
				}
				workers := &pathWorkers{nodes: 3, searches: make(map[string][]*internalpb.SearchResults)}
				for shard, channel := range pathChannels {
					for node := int64(0); node < workers.nodes; node++ {
						key := pathWorkerKey(channel, node)
						for i := 0; i < subs; i++ {
							resultTopK, resultMetric := topK, metric
							if hybrid {
								resultTopK, resultMetric = request.SubReqs[i].Topk, request.SubReqs[i].MetricType
							}
							rows := make([][]int64, nq)
							for query := range rows {
								rows[query] = pathRows(rng, shard, resultTopK)
							}
							result := pathSearchResult(rng, rows, resultTopK, resultMetric)
							ids := result.ResultData.GetIds().GetIntId().GetData()
							result.ResultData.FieldsData = append(result.ResultData.FieldsData, pathWideFields(ids)...)
							if elements {
								result.ResultData.ElementIndices = &schemapb.LongArray{}
								for range ids {
									result.ResultData.ElementIndices.Data = append(result.ResultData.ElementIndices.Data, rng.Int63n(2))
								}
							}
							if i > 0 { // Batch reports a node's storage reads once for all sub-searches.
								result.ScannedRemoteBytes, result.ScannedTotalBytes, result.CostAggregation = 0, 0, nil
								result.FeatureBits = workers.searches[key][0].FeatureBits
							}
							workers.searches[key] = append(workers.searches[key], result)
						}
					}
				}
				run := func(client queryclient.Client) pathOutput {
					return runPathSearch(pathSearchTask(t.Context(), mustNewSchemaInfo(pathSchema()), client, request, topK, offset, outputs...))
				}
				batch, stream, output, routed := runPathModes(t, workers, run)
				require.Zero(t, stream.code)
				require.True(t, routed)
				requireSamePathOutput(t, stream, output)
				requireSamePathOutput(t, stream, batch)

				// Batch and streaming count this quota differently, so the default
				// must choose Batch only if the result cannot reach it.
				savePathQuota(t, 1+rng.Int63n(12000))
				_, stream, output, _ = runPathModes(t, workers, run)
				requireSamePathOutput(t, stream, output)
			})
		}
	}
}

func TestSmallQueryMatchesStreaming(t *testing.T) {
	outputs := []string{"pk", "rank", "label", "body", "tags"}
	for _, kind := range []string{"page", "lookup", "order_by", "iterator", "iterator_for_best"} {
		for seed := int64(0); seed < 60; seed++ {
			t.Run(fmt.Sprintf("%s/%d", kind, seed), func(t *testing.T) {
				rng := rand.New(rand.NewSource(seed))
				limit, offset := 1+rng.Int63n(8), rng.Int63n(4)
				mode := reduce.IReduceNoOrder
				switch kind {
				case "iterator":
					mode, offset = reduce.IReduceInOrder, 0
				case "iterator_for_best":
					mode, offset = reduce.IReduceInOrderForBest, 0
				}
				workers := &pathWorkers{nodes: 3, queries: make(map[string]*internalpb.RetrieveResults)}
				for shard, channel := range pathChannels {
					for node := int64(0); node < workers.nodes; node++ {
						ids := pathRows(rng, shard, 20)
						slices.SortFunc(ids, func(a, b int64) int {
							if kind == "order_by" && a%7 != b%7 {
								return int(a%7 - b%7)
							}
							return int(a - b)
						})
						more := kind != "lookup" && len(ids) > int(limit+offset)
						if more {
							ids = ids[:limit+offset]
						}
						result := pathQueryResult(ids, 1+node)
						if len(ids) > 0 {
							result.FieldsData = append(result.FieldsData, pathWideFields(ids)...)
						}
						result.HasMoreResult = more
						result.ScannedRemoteBytes, result.ScannedTotalBytes = rng.Int63n(100), rng.Int63n(100)
						workers.queries[pathWorkerKey(channel, node)] = result
					}
				}
				run := func(client queryclient.Client) pathOutput {
					task := &QueryTask{
						ctx: t.Context(), schema: mustNewSchemaInfo(pathSchema()), viewQueryClient: client, request: &milvuspb.QueryRequest{},
						RetrieveRequest: &internalpb.RetrieveRequest{
							Base: commonpbutil.NewMsgBase(), Limit: limit + offset, ReduceType: int32(mode), OutputFieldsId: []int64{100, 101, 102, 103, 104, common.TimeStampField},
						},
						queryParams:      &queryParams{limit: limit, offset: offset, reduceType: mode, isIterator: mode != reduce.IReduceNoOrder},
						userOutputFields: outputs, translatedOutputFields: outputs,
					}
					switch kind {
					case "lookup":
						task.Limit, task.queryParams.limit, task.queryParams.offset, task.plan = typeutil.Unlimited, typeutil.Unlimited, 0, pathKeysPlan(80, true)
					case "order_by":
						task.OrderByFields = []*planpb.OrderByField{{FieldId: 101, Ascending: true}}
					}
					return runPathQuery(task)
				}
				batch, stream, output, routed := runPathModes(t, workers, run)
				require.Zero(t, stream.code)
				require.True(t, routed)
				requireSamePathOutput(t, stream, output)
				requireSamePathOutput(t, stream, batch)

				savePathQuota(t, 1+rng.Int63n(12000))
				_, stream, output, _ = runPathModes(t, workers, run)
				requireSamePathOutput(t, stream, output)
			})
		}
	}
}

// TestDefaultPathMatchesStreaming covers requests whose Batch result differs
// from, or depends on a detail shared with, the Streaming Reduce result.
func TestDefaultPathMatchesStreaming(t *testing.T) {
	const limit = -math.MaxFloat32
	wide := pathSchema()
	wide.Fields[2].TypeParams = pathParams(common.MaxLengthKey, 65535)
	wide.Fields[4].TypeParams = pathParams(common.MaxLengthKey, 1024, common.MaxCapacityKey, 1024)
	longColumn := func(field int64, values []int64) *schemapb.FieldData {
		return &schemapb.FieldData{FieldId: field, Type: schemapb.DataType_Int64, Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{
			Data: &schemapb.ScalarField_LongData{LongData: &schemapb.LongArray{Data: values}},
		}}}
	}
	stringColumn := func(field int64, values ...string) *schemapb.FieldData {
		return &schemapb.FieldData{FieldId: field, Type: schemapb.DataType_VarChar, ValidData: slices.Repeat([]bool{true}, len(values)), Field: &schemapb.FieldData_Scalars{
			Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: &schemapb.StringArray{Data: values}}},
		}}
	}
	arrayColumn := func(rows int) *schemapb.FieldData { // 4 KiB per row
		row := &schemapb.ScalarField{Data: &schemapb.ScalarField_StringData{StringData: &schemapb.StringArray{Data: slices.Repeat([]string{strings.Repeat("x", 1024)}, 4)}}}
		return &schemapb.FieldData{FieldId: 104, Type: schemapb.DataType_Array, ValidData: slices.Repeat([]bool{true}, rows), Field: &schemapb.FieldData_Scalars{
			Scalars: &schemapb.ScalarField{Data: &schemapb.ScalarField_ArrayData{ArrayData: &schemapb.ArrayArray{Data: slices.Repeat([]*schemapb.ScalarField{row}, rows), ElementType: schemapb.DataType_VarChar}}},
		}}
	}
	hits := func(topK int64, ids []int64, scores []float32, fields ...*schemapb.FieldData) *internalpb.SearchResults {
		data := &schemapb.SearchResultData{NumQueries: 1, TopK: topK, Topks: []int64{int64(len(ids))}, Ids: &schemapb.IDs{}, Scores: scores}
		for _, id := range ids {
			typeutil.AppendPKs(data.Ids, id)
		}
		if len(ids) > 0 {
			data.FieldsData = append(fields, longColumn(100, ids))
		}
		return &internalpb.SearchResults{Status: merr.Success(), MetricType: "IP", NumQueries: 1, TopK: topK, ResultData: data}
	}
	grouped := func(result *internalpb.SearchResults, values ...string) *internalpb.SearchResults {
		result.ResultData.GroupByFieldValues = []*schemapb.FieldData{stringColumn(102, values...)}
		return result
	}
	sequence := func(first, n int64) (ids []int64) {
		for i := int64(0); i < n; i++ {
			ids = append(ids, first+2*i)
		}
		return ids
	}
	first, second := pathWorkerKey(pathChannels[0], 0), pathWorkerKey(pathChannels[1], 0)
	otherNode := pathWorkerKey(pathChannels[0], 1)

	t.Run("lowest score", func(t *testing.T) {
		workers := &pathWorkers{nodes: 2, searches: map[string][]*internalpb.SearchResults{
			first:                             {hits(2, []int64{1}, []float32{1})},
			otherNode:                         {hits(2, []int64{2}, []float32{limit})},
			second:                            {hits(2, nil, nil)},
			pathWorkerKey(pathChannels[1], 1): {hits(2, nil, nil)},
		}}
		_, stream, output, routed := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
			return runPathSearch(pathSearchTask(t.Context(), mustNewSchemaInfo(wide), client, &internalpb.SearchRequest{Nq: 1, Topk: 2, MetricType: "IP"}, 2, 0))
		})
		require.True(t, routed)
		require.Equal(t, []int64{1, 2}, output.response.(*milvuspb.SearchResults).GetResults().GetIds().GetIntId().GetData())
		requireSamePathOutput(t, stream, output)
	})

	t.Run("grouped hybrid ranks follow the shard order", func(t *testing.T) {
		a, b := grouped(hits(2, []int64{2}, []float32{0.9}), "a"), grouped(hits(2, []int64{1}, []float32{0.1}), "b")
		workers := &pathWorkers{nodes: 1, searches: map[string][]*internalpb.SearchResults{first: {a, a}, second: {b, b}}}
		request := &internalpb.SearchRequest{Nq: 1, IsAdvanced: true, GroupByFieldId: 102, GroupByFieldIds: []int64{102}, GroupSize: 1}
		for field := int64(0); field < 2; field++ {
			request.SubReqs = append(request.SubReqs, &internalpb.SubSearchRequest{Nq: 1, Topk: 2, MetricType: "IP", FieldId: field, GroupByFieldId: 102, GroupSize: 1})
		}
		for range 20 { // The order of an unordered set varies between runs.
			_, stream, output, routed := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
				return runPathSearch(pathSearchTask(t.Context(), mustNewSchemaInfo(wide), client, request, 1, 0))
			})
			require.False(t, routed)
			require.Equal(t, []int64{2}, stream.response.(*milvuspb.SearchResults).GetResults().GetIds().GetIntId().GetData())
			requireSamePathOutput(t, stream, output)
		}
	})

	t.Run("equal hits keep the first shard", func(t *testing.T) {
		workers := &pathWorkers{nodes: 1, searches: map[string][]*internalpb.SearchResults{
			first:  {hits(1, []int64{1}, []float32{1}, longColumn(101, []int64{10}))},
			second: {hits(1, []int64{1}, []float32{1}, longColumn(101, []int64{20}))},
		}}
		for range 20 {
			batch, stream, output, routed := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
				return runPathSearch(pathSearchTask(t.Context(), mustNewSchemaInfo(wide), client, &internalpb.SearchRequest{Nq: 1, Topk: 1, MetricType: "IP", OutputFieldsId: []int64{101}}, 1, 0, "rank"))
			})
			require.True(t, routed)
			requireSamePathOutput(t, stream, output)
			requireSamePathOutput(t, stream, batch)
		}
	})

	t.Run("quota counts all Query shards together", func(t *testing.T) {
		savePathQuota(t, 100_000)
		workers := &pathWorkers{nodes: 1, queries: make(map[string]*internalpb.RetrieveResults)}
		for shard, key := range []string{first, second} {
			result := pathQueryResult(sequence(int64(shard), 20), 1)
			result.FieldsData = append(result.FieldsData, arrayColumn(20))
			workers.queries[key] = result
		}
		_, stream, output, _ := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
			return runPathQuery(&QueryTask{
				ctx: t.Context(), schema: mustNewSchemaInfo(wide), viewQueryClient: client, request: &milvuspb.QueryRequest{},
				RetrieveRequest: &internalpb.RetrieveRequest{Base: commonpbutil.NewMsgBase(), Limit: 40, OutputFieldsId: []int64{100, 104, common.TimeStampField}},
				queryParams:     &queryParams{limit: 40}, userOutputFields: []string{"pk", "tags"}, translatedOutputFields: []string{"pk", "tags"},
			})
		})
		require.Equal(t, merr.Code(merr.ErrParameterInvalid), output.code)
		requireSamePathOutput(t, stream, output)
	})

	t.Run("quota skips Search rows before the page", func(t *testing.T) {
		savePathQuota(t, 100_000)
		scores := func(first float32) (scores []float32) {
			for i := range 20 {
				scores = append(scores, first-float32(i))
			}
			return scores
		}
		workers := &pathWorkers{nodes: 2, searches: map[string][]*internalpb.SearchResults{
			first:                             {hits(40, sequence(0, 20), scores(100), arrayColumn(20))},
			otherNode:                         {hits(40, sequence(1, 20), scores(50), arrayColumn(20))},
			second:                            {hits(40, nil, nil)},
			pathWorkerKey(pathChannels[1], 1): {hits(40, nil, nil)},
		}}
		_, stream, output, _ := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
			return runPathSearch(pathSearchTask(t.Context(), mustNewSchemaInfo(wide), client, &internalpb.SearchRequest{Nq: 1, Topk: 40, Offset: 39, MetricType: "IP", OutputFieldsId: []int64{104}}, 1, 39, "tags"))
		})
		require.Zero(t, output.code)
		require.Equal(t, []int64{39}, output.response.(*milvuspb.SearchResults).GetResults().GetIds().GetIntId().GetData())
		requireSamePathOutput(t, stream, output)
	})

	t.Run("quota counts Search group values", func(t *testing.T) {
		savePathQuota(t, 8192)
		workers := &pathWorkers{nodes: 1, searches: map[string][]*internalpb.SearchResults{
			first:  {grouped(hits(1, []int64{1}, []float32{1}), strings.Repeat("g", 16<<10))},
			second: {hits(1, nil, nil)},
		}}
		_, stream, output, _ := runPathModes(t, workers, func(client queryclient.Client) pathOutput {
			request := &internalpb.SearchRequest{Nq: 1, Topk: 1, MetricType: "IP", GroupByFieldId: 102, GroupByFieldIds: []int64{102}, GroupSize: 1}
			return runPathSearch(pathSearchTask(t.Context(), mustNewSchemaInfo(wide), client, request, 1, 0))
		})
		require.Equal(t, merr.Code(merr.ErrParameterInvalid), output.code)
		requireSamePathOutput(t, stream, output)
	})
}
