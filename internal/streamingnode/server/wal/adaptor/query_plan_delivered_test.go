package adaptor

import (
	"context"
	"strconv"
	"testing"
	"time"

	"github.com/bytedance/mockey"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus/internal/streamingnode/server/resource"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/interceptors/timetick/mvcc"
	"github.com/milvus-io/milvus/internal/streamingnode/server/wal/replica"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/streaming/util/message"
	"github.com/milvus-io/milvus/pkg/v3/streaming/util/types"
	"github.com/milvus-io/milvus/pkg/v3/util/typeutil"
)

// newDeliveredTestWriter returns a writer whose WAL holds Insert 200 confirmed at
// 220, then Delete 250 and Insert 300 confirmed at 320. An idle confirmation at
// 340 was not appended. Insert 350 is acknowledged to its client only. The local
// scanner has delivered the confirmations up to delivered.
func newDeliveredTestWriter(t *testing.T, delivered uint64) (*walAdaptorImpl, *mvcc.MVCCManager) {
	w, manager, _ := newDeliveredTestWriterAt(t, 0, delivered)
	return w, manager
}

// newDeliveredTestWriterAt shifts every tick by base. The returned function
// delivers the remaining confirmations to the scanner.
func newDeliveredTestWriterAt(t *testing.T, base, delivered uint64) (*walAdaptorImpl, *mvcc.MVCCManager, func()) {
	data := func(kind message.MessageType, tick uint64) message.MutableMessage {
		return message.NewMutableMessageBeforeAppend(nil, map[string]string{"_t": strconv.FormatInt(int64(kind), 10), "_vc": replicaVC}).WithTimeTick(base + tick)
	}
	timeTick := func(tick uint64, persisted bool) message.MutableMessage {
		builder := message.NewTimeTickMessageBuilderV1().WithHeader(&message.TimeTickMessageHeader{}).WithBody(&message.TimeTickMsg{}).WithAllVChannel()
		if !persisted {
			builder.WithNotPersisted()
		}
		return builder.MustBuildMutable().WithTimeTick(base + tick)
	}
	manager := mvcc.NewMVCCManager(base + 100)
	manager.ApplyRecoveryBarrier(replicaVC, base+100)
	buffer := replica.NewBuffer(base + 90)
	if delivered >= 100 {
		buffer.Observe([]message.ImmutableMessage{newScannerTestMessage(t, base+100, "", message.MessageTypeRecoveryBarrier, true)}, base+100)
	}
	var remaining []func()
	for _, confirmed := range []struct {
		messages []message.MutableMessage
		tick     message.MutableMessage
	}{
		{messages: []message.MutableMessage{data(message.MessageTypeInsert, 200)}, tick: timeTick(220, true)},
		{messages: []message.MutableMessage{data(message.MessageTypeDelete, 250), data(message.MessageTypeInsert, 300)}, tick: timeTick(320, true)},
		{tick: timeTick(340, false)},
	} {
		var batch []message.ImmutableMessage
		for _, msg := range confirmed.messages {
			manager.UpdateMVCC(msg)
			batch = append(batch, msg.IntoImmutableMessage(nil))
		}
		tick := confirmed.tick.TimeTick()
		manager.QueryMVCC().Publish(queryMVCCMessages(batch), tick, nil)
		manager.UpdateMVCC(confirmed.tick)
		if !confirmed.tick.IsPersisted() {
			continue
		}
		deliver := func() { buffer.Observe(batch, tick) }
		if tick <= base+delivered {
			deliver()
		} else {
			remaining = append(remaining, deliver)
		}
	}
	manager.UpdateMVCC(data(message.MessageTypeInsert, 350))
	w := &walAdaptorImpl{
		roWALAdaptorImpl: &roWALAdaptorImpl{availableCtx: t.Context(), lifetime: typeutil.NewLifetime()},
		param:            &interceptors.InterceptorBuildParam{MVCCManager: manager},
		readSide:         &roWALAdaptorImpl{replicaBuffer: buffer},
	}
	return w, manager, func() {
		for _, deliver := range remaining {
			deliver()
		}
	}
}

func TestQueryPlanServesDeliveredPrefixWithinGuarantee(t *testing.T) {
	resource.InitForTest(t)
	const (
		strong     = commonpb.ConsistencyLevel_Strong
		session    = commonpb.ConsistencyLevel_Session
		bounded    = commonpb.ConsistencyLevel_Bounded
		eventually = commonpb.ConsistencyLevel_Eventually
	)
	latest := [2]uint64{350, 250}
	for _, tc := range []struct {
		name      string
		level     commonpb.ConsistencyLevel
		guarantee uint64
		delivered uint64
		noScanner bool
		want      [2]uint64
	}{
		{name: "bounded behind the last confirmation", level: bounded, guarantee: 150, delivered: 220, want: [2]uint64{200, 100}},
		{name: "bounded at the last confirmation", level: bounded, guarantee: 150, delivered: 320, want: [2]uint64{300, 250}},
		{name: "bounded exactly at the guarantee", level: bounded, guarantee: 220, delivered: 220, want: [2]uint64{200, 100}},
		{name: "bounded too old", level: bounded, guarantee: 221, delivered: 220, want: latest},
		{name: "bounded idle WAL", level: bounded, guarantee: 340, delivered: 320, want: [2]uint64{300, 250}},
		{name: "bounded idle WAL with an undelivered suffix", level: bounded, guarantee: 340, delivered: 220, want: latest},
		{name: "bounded beyond every confirmation", level: bounded, guarantee: 341, delivered: 320, want: latest},
		{name: "bounded without a guarantee", level: bounded, delivered: 320, want: latest},
		{name: "bounded without a local scanner", level: bounded, guarantee: 150, delivered: 320, noScanner: true, want: latest},
		{name: "eventually", level: eventually, guarantee: 1, delivered: 220, want: [2]uint64{200, 100}},
		{name: "eventually after a DDL", level: eventually, guarantee: 250, delivered: 220, want: latest},
		{name: "eventually without a baseline", level: eventually, guarantee: 1, want: latest},
		{name: "strong", level: strong, guarantee: 150, delivered: 320, want: latest},
		{name: "session", level: session, guarantee: 150, delivered: 320, want: latest},
	} {
		t.Run(tc.name, func(t *testing.T) {
			mockey.PatchConvey("plan", t, func() {
				w, manager := newDeliveredTestWriter(t, tc.delivered)
				if tc.noScanner {
					w.readSide = nil
				}
				mockey.Mock((*roWALAdaptorImpl).Channel).Return(types.PChannelInfo{AccessMode: types.AccessModeRW}).Build()
				syncs := mockey.Mock(mockey.GetMethod(resource.Resource().TimeTickInspector(), "TriggerSync")).To(func(types.PChannelInfo, bool) {
					pending := message.NewMutableMessageBeforeAppend(nil, map[string]string{"_t": strconv.FormatInt(int64(message.MessageTypeInsert), 10), "_vc": replicaVC}).WithTimeTick(350).IntoImmutableMessage(nil)
					manager.QueryMVCC().Publish(queryMVCCMessages([]message.ImmutableMessage{pending}), 350, nil)
				}).Build()
				plan := func(singleRead bool, want [2]uint64) {
					for _, req := range []*viewpb.GetQueryPlanRequest{
						{Request: &viewpb.GetQueryPlanRequest_LegacySearchRequest{LegacySearchRequest: &internalpb.SearchRequest{GuaranteeTimestamp: tc.guarantee}}},
						{Request: &viewpb.GetQueryPlanRequest_LegacyRetrieveRequest{LegacyRetrieveRequest: &internalpb.RetrieveRequest{GuaranteeTimestamp: tc.guarantee}}},
					} {
						req.Mvcc = &viewpb.GetQueryPlanRequest_ConsistencyLevel{ConsistencyLevel: tc.level}
						req.SingleRead = singleRead
						got, err := w.resolveQueryPlanMVCC(t.Context(), req, replicaVC)
						require.NoError(t, err)
						require.Equal(t, want, [2]uint64{got.GetGrowingTimetick(), got.GetTransformingTimetick()})
					}
				}
				plan(true, tc.want)
				if tc.want == latest {
					require.Equal(t, 1, syncs.Times())
				} else {
					require.Zero(t, syncs.Times(), "a delivered snapshot needs no TimeTick sync")
				}
				plan(false, latest) // An older Proxy, or one of two reads.
				require.Equal(t, 1, syncs.Times())
			})
		})
	}
}

// A new TimeTick needs a timestamp from the coordinator. While it is down an
// acknowledged write stays pending, and only reads that must cover it may wait.
func TestQueryPlanWithoutNewTimeTick(t *testing.T) {
	resource.InitForTest(t)
	mockey.PatchConvey("the pending write is never published", t, func() {
		w, _ := newDeliveredTestWriter(t, 320)
		mockey.Mock((*roWALAdaptorImpl).Channel).Return(types.PChannelInfo{AccessMode: types.AccessModeRW}).Build()
		mockey.Mock(mockey.GetMethod(resource.Resource().TimeTickInspector(), "TriggerSync")).Return().Build()
		for _, tc := range []struct {
			level     commonpb.ConsistencyLevel
			guarantee uint64
			twoReads  bool
			waits     bool
		}{
			{level: commonpb.ConsistencyLevel_Bounded, guarantee: 310},
			{level: commonpb.ConsistencyLevel_Eventually, guarantee: 1},
			{level: commonpb.ConsistencyLevel_Bounded, guarantee: 310, twoReads: true, waits: true},
			{level: commonpb.ConsistencyLevel_Strong, guarantee: 310, waits: true},
			{level: commonpb.ConsistencyLevel_Bounded, guarantee: 400, waits: true},
		} {
			timeout := 5 * time.Second
			if tc.waits {
				timeout = 50 * time.Millisecond
			}
			ctx, cancel := context.WithTimeout(t.Context(), timeout)
			got, err := w.resolveQueryPlanMVCC(ctx, &viewpb.GetQueryPlanRequest{
				SingleRead: !tc.twoReads,
				Mvcc:       &viewpb.GetQueryPlanRequest_ConsistencyLevel{ConsistencyLevel: tc.level},
				Request:    &viewpb.GetQueryPlanRequest_LegacyRetrieveRequest{LegacyRetrieveRequest: &internalpb.RetrieveRequest{GuaranteeTimestamp: tc.guarantee}},
			}, replicaVC)
			cancel()
			if tc.waits {
				require.ErrorIs(t, err, context.DeadlineExceeded)
				continue
			}
			require.NoError(t, err)
			require.EqualValues(t, 300, got.GetGrowingTimetick())
			require.EqualValues(t, 250, got.GetTransformingTimetick())
		}
	})
}
