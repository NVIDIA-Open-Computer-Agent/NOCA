// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"path/filepath"
	"strings"
	"testing"

	"github.com/NVIDIA/NOCA/internal/vm"
)

func TestVMTestLocalRequiresHealthyServices(t *testing.T) {
	oldStore, oldManager, oldOutput, oldOut := newVMStore, newVMManager, output, vmTestCmd.OutOrStdout()
	t.Cleanup(func() { newVMStore, newVMManager, output = oldStore, oldManager, oldOutput; vmTestCmd.SetOut(oldOut) })
	store := vm.NewFileStore(filepath.Join(t.TempDir(), "vms.yaml"))
	if err := store.Upsert(vm.Record{ID: "local", DisplayName: "local", Kind: vm.KindLocal}); err != nil {
		t.Fatal(err)
	}
	newVMStore = func() *vm.Store { return store }
	observationErr := errors.New("observation failed")
	for _, format := range []string{"text", "json"} {
		for _, state := range []vm.ServiceLifecycleState{vm.ServiceStateRunning, vm.ServiceStateDegraded, vm.ServiceStatePartial, vm.ServiceStateStopped, vm.ServiceStateConflict, vm.ServiceStateUnreachable, vm.ServiceStateError, ""} {
			t.Run(format+"/"+string(state), func(t *testing.T) {
				checkVMTestLocalState(t, format, state, observationErr)
			})
		}
	}
}

func checkVMTestLocalState(t *testing.T, format string, state vm.ServiceLifecycleState, observationErr error) {
	t.Helper()
	output = format
	newVMManager = func() vmManager {
		return &fakeVMManager{servicesStatusFn: func(_ context.Context, id string) (vm.ServiceLifecycleStatus, error) {
			if id != "local" {
				t.Fatalf("id=%q", id)
			}
			status := testLifecycleCLIStatus(state)
			if state == vm.ServiceStateError {
				return status, observationErr
			}
			return status, nil
		}}
	}
	var out bytes.Buffer
	vmTestCmd.SetOut(&out)
	err := vmTestCmd.RunE(vmTestCmd, []string{"local"})
	if (err == nil) != (state == vm.ServiceStateRunning) {
		t.Fatalf("state=%q error=%v", state, err)
	}
	if state == vm.ServiceStateError && !errors.Is(err, observationErr) {
		t.Fatalf("lost observation error: %v", err)
	}
	checkVMTestLocalOutput(t, format, state, &out)
}

func checkVMTestLocalOutput(t *testing.T, format string, state vm.ServiceLifecycleState, out *bytes.Buffer) {
	t.Helper()
	if format == "json" {
		var status vm.ServiceLifecycleStatus
		if err := json.Unmarshal(out.Bytes(), &status); err != nil {
			t.Fatal(err)
		}
		if status.State != state {
			t.Fatalf("lost status: %+v", status)
		}
	} else if state != "" && !strings.Contains(out.String(), "services: "+string(state)) {
		t.Fatalf("missing status: %s", out.String())
	}
}
