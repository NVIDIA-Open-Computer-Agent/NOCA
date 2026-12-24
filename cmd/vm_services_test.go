// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"github.com/spf13/cobra"

	"github.com/NVIDIA/NOCA/internal/vm"
)

func TestVMServicesCommandsDelegateToManager(t *testing.T) {
	tests := []struct {
		name      string
		command   *cobra.Command
		configure func(*fakeVMManager, func(context.Context, string) (vm.ServiceLifecycleStatus, error))
	}{
		{name: "status", command: vmServicesStatusCmd, configure: func(f *fakeVMManager, fn func(context.Context, string) (vm.ServiceLifecycleStatus, error)) {
			f.servicesStatusFn = fn
		}},
		{name: "start", command: vmServicesStartCmd, configure: func(f *fakeVMManager, fn func(context.Context, string) (vm.ServiceLifecycleStatus, error)) {
			f.servicesStartFn = fn
		}},
		{name: "stop", command: vmServicesStopCmd, configure: func(f *fakeVMManager, fn func(context.Context, string) (vm.ServiceLifecycleStatus, error)) {
			f.servicesStopFn = fn
		}},
		{name: "restart", command: vmServicesRestartCmd, configure: func(f *fakeVMManager, fn func(context.Context, string) (vm.ServiceLifecycleStatus, error)) {
			f.servicesRestartFn = fn
		}},
	}

	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			oldFactory := newVMManager
			t.Cleanup(func() { newVMManager = oldFactory })
			fake := &fakeVMManager{}
			var gotID string
			test.configure(fake, func(_ context.Context, id string) (vm.ServiceLifecycleStatus, error) {
				gotID = id
				return testLifecycleCLIStatus(vm.ServiceStateRunning), nil
			})
			newVMManager = func() vmManager { return fake }
			var out bytes.Buffer
			cmd := test.command
			oldOut := cmd.OutOrStdout()
			t.Cleanup(func() { cmd.SetOut(oldOut) })
			cmd.SetOut(&out)

			if err := cmd.RunE(cmd, []string{"windows-ax"}); err != nil {
				t.Fatalf("RunE() error = %v", err)
			}
			if gotID != "windows-ax" || !strings.Contains(out.String(), "VM windows-ax services: running") {
				t.Fatalf("id = %q, output = %q", gotID, out.String())
			}
		})
	}
}

func TestVMServicesStatusRendersPerServiceDiagnostics(t *testing.T) {
	status := testLifecycleCLIStatus(vm.ServiceStateDegraded)
	status.Services[0].Ready = false
	status.Services[0].Diagnostic = "readiness check returned HTTP 503"
	status.Diagnostic = "all NOCA services are live but at least one is not ready"
	var out bytes.Buffer
	if err := renderVMServicesStatus(&out, status); err != nil {
		t.Fatalf("renderVMServicesStatus() error = %v", err)
	}
	for _, want := range []string{"SERVICE", "computer", "8000", "101", "readiness check returned HTTP 503", "Diagnostic:"} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("output = %q, want %q", out.String(), want)
		}
	}
}

func TestVMServicesJSONIsStructuredAndDoesNotLeakCredentials(t *testing.T) {
	oldOutput := output
	t.Cleanup(func() { output = oldOutput })
	output = "json"
	status := testLifecycleCLIStatus(vm.ServiceStateRunning)
	var out bytes.Buffer
	if err := renderVMServicesResult(&out, status, nil); err != nil {
		t.Fatalf("renderVMServicesResult() error = %v", err)
	}
	var decoded vm.ServiceLifecycleStatus
	if err := json.Unmarshal(out.Bytes(), &decoded); err != nil {
		t.Fatalf("Unmarshal() error = %v", err)
	}
	if decoded.State != vm.ServiceStateRunning || len(decoded.Services) != 3 {
		t.Fatalf("decoded = %#v", decoded)
	}
	if strings.Contains(out.String(), "token") || strings.Contains(out.String(), "password") {
		t.Fatalf("JSON leaked credential fields: %s", out.String())
	}
}

func TestVMServicesJSONEmitsStructuredStatusBeforeReturningOperationError(t *testing.T) {
	oldOutput := output
	t.Cleanup(func() { output = oldOutput })
	output = "json"
	wantErr := errors.New("ssh: unable to authenticate")
	status := vm.ServiceLifecycleStatus{
		VM: "linux-vm", Platform: "linux-arm64", State: vm.ServiceStateUnreachable, Error: wantErr.Error(),
	}
	var out bytes.Buffer
	err := renderVMServicesResult(&out, status, wantErr)
	if !errors.Is(err, wantErr) {
		t.Fatalf("renderVMServicesResult() error = %v", err)
	}
	var decoded vm.ServiceLifecycleStatus
	if decodeErr := json.Unmarshal(out.Bytes(), &decoded); decodeErr != nil {
		t.Fatalf("Unmarshal() error = %v; output = %q", decodeErr, out.String())
	}
	if decoded.State != vm.ServiceStateUnreachable || decoded.Error != wantErr.Error() || decoded.Platform != "linux-arm64" {
		t.Fatalf("decoded = %#v", decoded)
	}
}

func TestVMServicesConflictRendersStatusBeforeReturningError(t *testing.T) {
	status := testLifecycleCLIStatus(vm.ServiceStateConflict)
	status.Diagnostic = "required port is foreign"
	wantErr := errors.New("refusing to stop foreign listener")
	var out bytes.Buffer
	err := renderVMServicesResult(&out, status, wantErr)
	if !errors.Is(err, wantErr) || !strings.Contains(out.String(), "services: conflict") || !strings.Contains(out.String(), "required port is foreign") {
		t.Fatalf("error = %v, output = %q", err, out.String())
	}
}

func testLifecycleCLIStatus(state vm.ServiceLifecycleState) vm.ServiceLifecycleStatus {
	return vm.ServiceLifecycleStatus{
		VM: "windows-ax", Platform: "windows", Version: "0.0.66-dev-v42", State: state,
		Services: []vm.ServiceProcessStatus{
			{Name: "computer", Port: 8000, ProcessID: 101, Listening: true, Owned: true, Live: true, Ready: true},
			{Name: "browser", Port: 8001, ProcessID: 102, Listening: true, Owned: true, Live: true, Ready: true},
			{Name: "terminal", Port: 8002, ProcessID: 103, Listening: true, Owned: true, Live: true, Ready: true},
		},
	}
}
