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

package grpcclient

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math/rand"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/encoding"
	"google.golang.org/grpc/mem"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
)

// benchPassages takes two passages of about the given size from each design
// document of this repository. They compress like the text users store, unlike
// random characters or a repeated sentence.
func benchPassages(b *testing.B, rows, size int) []string {
	files, err := filepath.Glob("../../../docs/design-docs/design_docs/*.md")
	require.NoError(b, err)
	passages := make([]string, 0, rows)
	for _, file := range files {
		content, err := os.ReadFile(file)
		require.NoError(b, err)
		text := string(content)
		for i := 0; i < 2 && len(text) > size && len(passages) < rows; i++ {
			passages = append(passages, strings.ToValidUTF8(text[:size], ""))
			text = text[size:]
		}
	}
	require.Len(b, passages, rows)
	// Neighboring results usually come from different documents.
	rand.New(rand.NewSource(1)).Shuffle(rows, func(i, j int) { passages[i], passages[j] = passages[j], passages[i] })
	return passages
}

func benchSearchResult(b *testing.B, rows int, fields ...*schemapb.FieldData) []byte {
	rng := rand.New(rand.NewSource(2))
	ids, scores := make([]int64, rows), make([]float32, rows)
	for i := range ids {
		ids[i] = 460000000000000000 + rng.Int63n(1_000_000_000)
		scores[i] = 1 - float32(i)*0.0003 - rng.Float32()*0.0001
	}
	payload, err := proto.Marshal(&schemapb.SearchResultData{
		NumQueries: 1,
		TopK:       int64(rows),
		Topks:      []int64{int64(rows)},
		Ids:        &schemapb.IDs{IdField: &schemapb.IDs_IntId{IntId: &schemapb.LongArray{Data: ids}}},
		Scores:     scores,
		FieldsData: fields,
	})
	require.NoError(b, err)
	return payload
}

func benchTextField(values []string) *schemapb.FieldData {
	return &schemapb.FieldData{
		Type:      schemapb.DataType_VarChar,
		FieldName: "text",
		FieldId:   101,
		Field: &schemapb.FieldData_Scalars{Scalars: &schemapb.ScalarField{
			Data: &schemapb.ScalarField_StringData{StringData: &schemapb.StringArray{Data: values}},
		}},
	}
}

// BenchmarkSearchResultCompression compares the algorithms on search results
// whose compressibility differs. wire-B/op is the size sent over the network.
func BenchmarkSearchResultCompression(b *testing.B) {
	rng := rand.New(rand.NewSource(3))
	const rows, width, dim = 100, 1024, 768

	hexRows := make([]string, rows)
	for i := range hexRows {
		raw := make([]byte, width/2)
		rng.Read(raw)
		hexRows[i] = hex.EncodeToString(raw)
	}
	textRows := benchPassages(b, rows, width)
	jsonRows := make([]string, rows)
	for i, passage := range benchPassages(b, rows, width*3/4) {
		row, err := json.Marshal(map[string]any{
			"doc_id":     fmt.Sprintf("%08x-%04x", rng.Uint32(), rng.Intn(1<<16)),
			"source":     fmt.Sprintf("https://docs.example.com/articles/%d", rng.Intn(1_000_000)),
			"created_at": 1700000000 + rng.Int63n(50_000_000),
			"language":   []string{"en", "de", "ja"}[rng.Intn(3)],
			"page":       rng.Intn(300),
			"content":    passage,
		})
		require.NoError(b, err)
		jsonRows[i] = string(row)
	}
	vectors := make([]float32, rows*dim)
	for i := range vectors {
		vectors[i] = float32(rng.NormFloat64() * 0.036)
	}

	for _, payload := range []struct {
		name string
		data []byte
	}{
		{"random_hex_100KB", benchSearchResult(b, rows, benchTextField(hexRows))},
		{"english_100KB", benchSearchResult(b, rows, benchTextField(textRows))},
		{"json_100KB", benchSearchResult(b, rows, benchTextField(jsonRows))},
		{"float_vector_300KB", benchSearchResult(b, rows, &schemapb.FieldData{
			Type:      schemapb.DataType_FloatVector,
			FieldName: "vector",
			FieldId:   102,
			Field: &schemapb.FieldData_Vectors{Vectors: &schemapb.VectorField{
				Dim:  dim,
				Data: &schemapb.VectorField_FloatVector{FloatVector: &schemapb.FloatArray{Data: vectors}},
			}},
		})},
		{"top10_ids_only", benchSearchResult(b, 10)},
		{"top10_english_10KB", benchSearchResult(b, 10, benchTextField(textRows[:10]))},
	} {
		for _, name := range []string{Zstd, S2} {
			compressor := encoding.GetCompressor(name)
			compress := func(b *testing.B, dst *bytes.Buffer) {
				dst.Reset()
				w, err := compressor.Compress(dst)
				require.NoError(b, err)
				_, err = w.Write(payload.data)
				require.NoError(b, err)
				require.NoError(b, w.Close())
			}
			var frame bytes.Buffer
			compress(b, &frame)

			b.Run(payload.name+"/"+name+"/compress", func(b *testing.B) {
				b.SetBytes(int64(len(payload.data)))
				var dst bytes.Buffer
				for i := 0; i < b.N; i++ {
					compress(b, &dst)
				}
				b.ReportMetric(float64(len(payload.data)), "raw-B/op")
				b.ReportMetric(float64(frame.Len()), "wire-B/op")
			})
			b.Run(payload.name+"/"+name+"/decompress", func(b *testing.B) {
				b.SetBytes(int64(len(payload.data)))
				for i := 0; i < b.N; i++ {
					reader, err := compressor.Decompress(bytes.NewReader(frame.Bytes()))
					require.NoError(b, err)
					// The way grpc consumes the reader, see BenchmarkDecompress.
					out, err := mem.ReadAll(io.LimitReader(reader, maxBenchRecvSize), mem.DefaultBufferPool())
					require.NoError(b, err)
					require.Equal(b, len(payload.data), out.Len())
					out.Free()
				}
			})
		}
	}
}
