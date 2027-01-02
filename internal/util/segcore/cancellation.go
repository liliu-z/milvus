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

package segcore

/*
#cgo pkg-config: milvus_core

#include "segcore/segment_c.h"
*/
import "C"

import (
	"context"
	"sync"
	"unsafe"
)

// CancellationGuard manages a C cancellation source with proper lifecycle management.
// It monitors context cancellation and propagates it to the C layer, ensuring
// proper cleanup to prevent use-after-free issues.
type CancellationGuard struct {
	source    C.CLoadCancellationSource
	stop      func() bool
	done      chan struct{} // closed after the cancellation has reached the C layer
	closeOnce sync.Once
}

// NewCancellationGuard creates a new CancellationGuard that monitors the provided
// context for cancellation and propagates it to the C layer. Searches take a guard
// for every segment, so a goroutine runs only if the context is canceled.
func NewCancellationGuard(ctx context.Context) *CancellationGuard {
	guard := &CancellationGuard{
		source: C.NewLoadCancellationSource(),
		done:   make(chan struct{}),
	}
	guard.stop = context.AfterFunc(ctx, func() {
		defer close(guard.done)
		guard.cancelSource()
	})
	return guard
}

func (g *CancellationGuard) cancelSource() {
	C.CancelLoadCancellationSource(g.source)
}

func (g *CancellationGuard) releaseSource() {
	C.ReleaseLoadCancellationSource(g.source)
}

// Source returns the underlying C cancellation source handle.
func (g *CancellationGuard) Source() unsafe.Pointer {
	return unsafe.Pointer(g.source)
}

// Close releases the cancellation guard resources. Calls after the first one
// do nothing.
// It waits for a cancellation that has already started before releasing the
// C resources, preventing use-after-free.
func (g *CancellationGuard) Close() {
	g.closeOnce.Do(func() {
		if !g.stop() {
			<-g.done
		}
		g.releaseSource()
	})
}
