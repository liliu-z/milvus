package handler

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/metadata"

	"github.com/milvus-io/milvus/pkg/v3/streaming/util/types"
)

func TestQueryViewPChannelMetadata(t *testing.T) {
	want := types.PChannelInfo{Name: "p", Term: 3, WALReplicaID: 2, AccessMode: types.AccessModeRO}
	md, ok := metadata.FromOutgoingContext(EncodeQueryViewPChannelToOutgoingContext(context.Background(), want))
	require.True(t, ok)
	got, err := DecodeQueryViewPChannelFromIncomingContext(metadata.NewIncomingContext(context.Background(), md))
	require.NoError(t, err)
	require.Equal(t, want, got)

	_, err = DecodeQueryViewPChannelFromIncomingContext(context.Background())
	require.ErrorContains(t, err, "query view pchannel metadata is missing")
	_, err = DecodeQueryViewPChannelFromIncomingContext(metadata.NewIncomingContext(context.Background(), metadata.MD{}))
	require.ErrorContains(t, err, "query view pchannel name is missing")
}
