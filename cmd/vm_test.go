// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/spf13/viper"

	"github.com/NVIDIA/NOCA/internal/config"
	"github.com/NVIDIA/NOCA/internal/openshell"
	"github.com/NVIDIA/NOCA/internal/sandbox"
	"github.com/NVIDIA/NOCA/internal/sandboxcfg"
	"github.com/NVIDIA/NOCA/internal/sandboxpkg"
	"github.com/NVIDIA/NOCA/internal/vm"
	"go.yaml.in/yaml/v3"
)

func TestVMCreateUsesConfiguredServicesVersion(t *testing.T) {
	oldFactory := newVMManager
	oldVerbose := verbose
	defer func() { newVMManager = oldFactory }()
	t.Cleanup(func() { verbose = oldVerbose })

	var gotVersion string
	var out bytes.Buffer
	oldOut := vmCreateCmd.OutOrStdout()
	t.Cleanup(func() { vmCreateCmd.SetOut(oldOut) })
	newVMManager = func() vmManager {
		return &fakeVMManager{
			createFn: func(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
				gotVersion = opts.NOCAServicesVersion
				return vm.Record{DisplayName: "vm-alpha", Address: "192.168.64.8"}, nil
			},
		}
	}

	viper.Set("noca_services_version", "0.0.60")
	t.Cleanup(func() {
		viper.Set("noca_services_version", "")
	})
	vmCreateCmd.SetOut(&out)

	if err := vmCreateCmd.RunE(vmCreateCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if gotVersion != "0.0.60" {
		t.Fatalf("NOCAServicesVersion = %q, want 0.0.60", gotVersion)
	}
	if got := out.String(); !strings.Contains(got, "created vm vm-alpha at 192.168.64.8") {
		t.Fatalf("output = %q, want create confirmation", got)
	}
}

func TestVMCreateServiceTagFlagOverridesConfiguredServicesVersion(t *testing.T) {
	oldFactory := newVMManager
	oldVerbose := verbose
	defer func() { newVMManager = oldFactory }()
	t.Cleanup(func() {
		verbose = oldVerbose
		resetVMCreateFlags(t)
	})

	var gotVersion string
	var out bytes.Buffer
	oldOut := vmCreateCmd.OutOrStdout()
	t.Cleanup(func() { vmCreateCmd.SetOut(oldOut) })
	newVMManager = func() vmManager {
		return &fakeVMManager{
			createFn: func(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
				gotVersion = opts.NOCAServicesVersion
				return vm.Record{DisplayName: "vm-alpha", Address: "192.168.64.8"}, nil
			},
		}
	}

	viper.Set("noca_services_version", "0.0.60")
	t.Cleanup(func() { viper.Set("noca_services_version", "") })
	if err := vmCreateCmd.Flags().Set("service-tag", "v0.0.6"); err != nil {
		t.Fatalf("set --service-tag: %v", err)
	}
	vmCreateCmd.SetOut(&out)

	if err := vmCreateCmd.RunE(vmCreateCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if gotVersion != "0.0.6" {
		t.Fatalf("NOCAServicesVersion = %q, want 0.0.6", gotVersion)
	}
}

func TestVMCreatePrintsDefaultProgressToStderrWithoutVerbose(t *testing.T) {
	oldFactory := newVMManager
	oldVerbose := verbose
	defer func() { newVMManager = oldFactory }()
	t.Cleanup(func() { verbose = oldVerbose })

	var out bytes.Buffer
	var errOut bytes.Buffer
	oldOut := vmCreateCmd.OutOrStdout()
	oldErr := vmCreateCmd.ErrOrStderr()
	t.Cleanup(func() {
		vmCreateCmd.SetOut(oldOut)
		vmCreateCmd.SetErr(oldErr)
	})

	newVMManager = func() vmManager {
		return &fakeVMManager{
			createFn: func(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
				opts.Progress(vm.CreateProgressEvent{
					Kind:    vm.CreateProgressMilestone,
					Stage:   vm.CreateProgressStageCheckMultipass,
					Message: "checking Multipass availability",
				})
				return vm.Record{DisplayName: "vm-alpha", Address: "192.168.64.8"}, nil
			},
		}
	}

	vmCreateCmd.SetOut(&out)
	vmCreateCmd.SetErr(&errOut)

	if err := vmCreateCmd.RunE(vmCreateCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if got := errOut.String(); !strings.Contains(got, "[CHECK] Checking Multipass availability") {
		t.Fatalf("stderr = %q, want default progress milestone", got)
	}
	if got := out.String(); strings.Count(got, "\n") != 3 || !strings.Contains(got, "created vm vm-alpha at 192.168.64.8") || !strings.Contains(got, "View credentials with: noca vm credentials vm-alpha") || !strings.Contains(got, "Link a sandbox with: noca sandbox link <sandbox-name> vm-alpha") {
		t.Fatalf("stdout = %q, want create confirmation plus credentials and linking guidance", got)
	}
}

func TestVMCreateVerbosePrintsDetailEventsToStderr(t *testing.T) {
	oldFactory := newVMManager
	oldVerbose := verbose
	defer func() { newVMManager = oldFactory }()
	t.Cleanup(func() { verbose = oldVerbose })

	var out bytes.Buffer
	var errOut bytes.Buffer
	oldOut := vmCreateCmd.OutOrStdout()
	oldErr := vmCreateCmd.ErrOrStderr()
	t.Cleanup(func() {
		vmCreateCmd.SetOut(oldOut)
		vmCreateCmd.SetErr(oldErr)
	})

	verbose = true
	newVMManager = func() vmManager {
		return &fakeVMManager{
			createFn: func(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
				opts.Progress(vm.CreateProgressEvent{
					Kind:    vm.CreateProgressDetail,
					Stage:   vm.CreateProgressStageDiscoverIP,
					Message: "resolved IP address 192.168.64.8 for vm-alpha",
				})
				return vm.Record{DisplayName: "vm-alpha", Address: "192.168.64.8"}, nil
			},
		}
	}

	vmCreateCmd.SetOut(&out)
	vmCreateCmd.SetErr(&errOut)

	if err := vmCreateCmd.RunE(vmCreateCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if got := errOut.String(); !strings.Contains(got, "resolved IP address 192.168.64.8 for vm-alpha") {
		t.Fatalf("stderr = %q, want verbose detail output", got)
	}
}

func TestVMCreateSuppressesDetailEventsWithoutVerbose(t *testing.T) {
	oldFactory := newVMManager
	oldVerbose := verbose
	defer func() { newVMManager = oldFactory }()
	t.Cleanup(func() { verbose = oldVerbose })

	var out bytes.Buffer
	var errOut bytes.Buffer
	oldOut := vmCreateCmd.OutOrStdout()
	oldErr := vmCreateCmd.ErrOrStderr()
	t.Cleanup(func() {
		vmCreateCmd.SetOut(oldOut)
		vmCreateCmd.SetErr(oldErr)
	})

	newVMManager = func() vmManager {
		return &fakeVMManager{
			createFn: func(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
				opts.Progress(vm.CreateProgressEvent{
					Kind:    vm.CreateProgressDetail,
					Stage:   vm.CreateProgressStageDiscoverIP,
					Message: "resolved IP address 192.168.64.8 for vm-alpha",
				})
				return vm.Record{DisplayName: "vm-alpha", Address: "192.168.64.8"}, nil
			},
		}
	}

	vmCreateCmd.SetOut(&out)
	vmCreateCmd.SetErr(&errOut)

	if err := vmCreateCmd.RunE(vmCreateCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if got := errOut.String(); strings.Contains(got, "resolved IP address 192.168.64.8 for vm-alpha") {
		t.Fatalf("stderr = %q, want detail output suppressed without verbose", got)
	}
}

func TestVMCreateIgnoresSuccessOutputWriteFailure(t *testing.T) {
	oldFactory := newVMManager
	oldVerbose := verbose
	defer func() { newVMManager = oldFactory }()
	t.Cleanup(func() { verbose = oldVerbose })

	oldOut := vmCreateCmd.OutOrStdout()
	t.Cleanup(func() { vmCreateCmd.SetOut(oldOut) })

	newVMManager = func() vmManager {
		return &fakeVMManager{
			createFn: func(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
				return vm.Record{DisplayName: "vm-alpha", Address: "192.168.64.8"}, nil
			},
		}
	}

	vmCreateCmd.SetOut(errWriter{err: errors.New("broken pipe")})

	if err := vmCreateCmd.RunE(vmCreateCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v, want nil after create succeeds", err)
	}
}

func TestVMCreateSuccessLineUsesReturnedRecordAddress(t *testing.T) {
	oldFactory := newVMManager
	oldVerbose := verbose
	defer func() { newVMManager = oldFactory }()
	t.Cleanup(func() { verbose = oldVerbose })

	var out bytes.Buffer
	var errOut bytes.Buffer
	oldOut := vmCreateCmd.OutOrStdout()
	oldErr := vmCreateCmd.ErrOrStderr()
	t.Cleanup(func() {
		vmCreateCmd.SetOut(oldOut)
		vmCreateCmd.SetErr(oldErr)
	})

	newVMManager = func() vmManager {
		return &fakeVMManager{
			createFn: func(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
				opts.Progress(vm.CreateProgressEvent{
					Kind:    vm.CreateProgressStart,
					Stage:   vm.CreateProgressStageValidateSSH,
					Message: "validating SSH connectivity to 192.168.2.9:22",
				})
				opts.Progress(vm.CreateProgressEvent{
					Kind:    vm.CreateProgressFinish,
					Stage:   vm.CreateProgressStageValidateSSH,
					Message: "validated SSH connectivity to 192.168.2.9:22",
				})
				return vm.Record{DisplayName: "vm-alpha", Address: "192.168.2.8"}, nil
			},
		}
	}

	vmCreateCmd.SetOut(&out)
	vmCreateCmd.SetErr(&errOut)

	if err := vmCreateCmd.RunE(vmCreateCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if got := out.String(); !strings.Contains(got, "created vm vm-alpha at 192.168.2.8") {
		t.Fatalf("stdout = %q, want returned record address", got)
	}
}

func TestVMCreatePrintsDirectDesktopURLAndCredentialsHint(t *testing.T) {
	oldFactory := newVMManager
	oldVerbose := verbose
	oldPrepare := prepareCreatedNoVNC
	defer func() { newVMManager = oldFactory }()
	t.Cleanup(func() {
		verbose = oldVerbose
		prepareCreatedNoVNC = oldPrepare
	})

	var out bytes.Buffer
	oldOut := vmCreateCmd.OutOrStdout()
	t.Cleanup(func() { vmCreateCmd.SetOut(oldOut) })
	calledPrepareCreatedNoVNC := false
	var preparedRecord vm.Record
	prepareCreatedNoVNC = func(record vm.Record) (vm.Record, error) {
		calledPrepareCreatedNoVNC = true
		record.DesktopWebURL = ""
		preparedRecord = record
		return record, nil
	}

	newVMManager = func() vmManager {
		return &fakeVMManager{
			createFn: func(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
				return vm.Record{
					DisplayName:   "vm-alpha",
					Kind:          vm.KindMultipass,
					Address:       "192.168.64.8",
					Username:      "ubuntu",
					DesktopWebURL: "http://127.0.0.1:16436/vnc.html?autoconnect=true&resize=scale",
				}, nil
			},
		}
	}

	vmCreateCmd.SetOut(&out)

	if err := vmCreateCmd.RunE(vmCreateCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if !calledPrepareCreatedNoVNC {
		t.Fatal("prepareCreatedNoVNC was not called")
	}
	if preparedRecord.DesktopWebURL != "" {
		t.Fatalf("prepared record DesktopWebURL = %q, want empty", preparedRecord.DesktopWebURL)
	}
	noVNCPort := vm.MultipassNoVNCLocalPort("vm-alpha")
	for _, want := range []string{
		fmt.Sprintf("Desktop tunnel: noca vm tunnel vm-alpha --local-port %d", noVNCPort),
		fmt.Sprintf("View desktop: http://127.0.0.1:%d/vnc.html?autoconnect=true&resize=scale", noVNCPort),
		"View credentials with: noca vm credentials vm-alpha",
		"Link a sandbox with: noca sandbox link <sandbox-name> vm-alpha",
	} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("stdout = %q, want %q", out.String(), want)
		}
	}
}

func TestVMCreateNonInteractiveProgressDoesNotUseSpinnerControl(t *testing.T) {
	oldFactory := newVMManager
	oldVerbose := verbose
	defer func() { newVMManager = oldFactory }()
	t.Cleanup(func() { verbose = oldVerbose })

	var out bytes.Buffer
	var errOut bytes.Buffer
	oldOut := vmCreateCmd.OutOrStdout()
	oldErr := vmCreateCmd.ErrOrStderr()
	t.Cleanup(func() {
		vmCreateCmd.SetOut(oldOut)
		vmCreateCmd.SetErr(oldErr)
	})

	newVMManager = func() vmManager {
		return &fakeVMManager{
			createFn: func(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
				opts.Progress(vm.CreateProgressEvent{Kind: vm.CreateProgressStart, Stage: vm.CreateProgressStageLaunchVM, Message: "launching Multipass VM vm-alpha"})
				opts.Progress(vm.CreateProgressEvent{Kind: vm.CreateProgressFinish, Stage: vm.CreateProgressStageLaunchVM, Message: "launched Multipass VM vm-alpha"})
				return vm.Record{DisplayName: "vm-alpha", Address: "192.168.64.8"}, nil
			},
		}
	}

	vmCreateCmd.SetOut(&out)
	vmCreateCmd.SetErr(&errOut)

	if err := vmCreateCmd.RunE(vmCreateCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if strings.Contains(errOut.String(), "\r") {
		t.Fatalf("stderr = %q, want plain non-interactive output", errOut.String())
	}
	if !strings.Contains(errOut.String(), "[BASE] Launching Multipass VM vm-alpha") {
		t.Fatalf("stderr = %q, want non-interactive start message", errOut.String())
	}
}

func TestVMCreateInteractiveProgressUsesPlainLines(t *testing.T) {
	oldFactory := newVMManager
	oldVerbose := verbose
	defer func() { newVMManager = oldFactory }()
	t.Cleanup(func() {
		verbose = oldVerbose
	})

	var out bytes.Buffer
	var errOut bytes.Buffer
	oldOut := vmCreateCmd.OutOrStdout()
	oldErr := vmCreateCmd.ErrOrStderr()
	t.Cleanup(func() {
		vmCreateCmd.SetOut(oldOut)
		vmCreateCmd.SetErr(oldErr)
	})

	newVMManager = func() vmManager {
		return &fakeVMManager{
			createFn: func(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
				opts.Progress(vm.CreateProgressEvent{Kind: vm.CreateProgressStart, Stage: vm.CreateProgressStageLaunchVM, Message: "launching Multipass VM vm-alpha"})
				opts.Progress(vm.CreateProgressEvent{Kind: vm.CreateProgressFinish, Stage: vm.CreateProgressStageLaunchVM, Message: "launched Multipass VM vm-alpha"})
				return vm.Record{DisplayName: "vm-alpha", Address: "192.168.64.8"}, nil
			},
		}
	}

	vmCreateCmd.SetOut(&out)
	vmCreateCmd.SetErr(&errOut)

	if err := vmCreateCmd.RunE(vmCreateCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if got := errOut.String(); strings.Contains(got, "\r") || !strings.Contains(got, "[BASE] Launching Multipass VM vm-alpha\n") || !strings.Contains(got, "[OK] Launched Multipass VM vm-alpha\n") {
		t.Fatalf("stderr = %q, want labeled progress lines", got)
	}
}

func TestVMCreateAllowsMissingServicesVersion(t *testing.T) {
	oldFactory := newVMManager
	defer func() { newVMManager = oldFactory }()

	var gotVersion string
	var out bytes.Buffer
	oldOut := vmCreateCmd.OutOrStdout()
	t.Cleanup(func() { vmCreateCmd.SetOut(oldOut) })
	newVMManager = func() vmManager {
		return &fakeVMManager{
			createFn: func(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
				gotVersion = opts.NOCAServicesVersion
				return vm.Record{DisplayName: "vm-alpha", Address: "192.168.64.8"}, nil
			},
		}
	}

	viper.Set("noca_services_version", "")
	t.Cleanup(func() { viper.Set("noca_services_version", "") })
	vmCreateCmd.SetOut(&out)

	if err := vmCreateCmd.RunE(vmCreateCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if gotVersion != "" {
		t.Fatalf("NOCAServicesVersion = %q, want empty", gotVersion)
	}
	if got := out.String(); !strings.Contains(got, "created vm vm-alpha at 192.168.64.8") {
		t.Fatalf("output = %q, want create confirmation", got)
	}
}

func TestVMCreateRuntimeErrorDoesNotPrintUsage(t *testing.T) {
	oldFactory := newVMManager
	defer func() { newVMManager = oldFactory }()

	var out bytes.Buffer
	var errOut bytes.Buffer
	oldOut := rootCmd.OutOrStdout()
	oldErr := rootCmd.ErrOrStderr()
	t.Cleanup(func() {
		rootCmd.SetOut(oldOut)
		rootCmd.SetErr(oldErr)
		rootCmd.SetArgs(nil)
	})

	newVMManager = func() vmManager {
		return &fakeVMManager{
			createFn: func(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
				return vm.Record{}, errors.New("guest package installation failed; verify the VM can reach Ubuntu package mirrors")
			},
		}
	}

	rootCmd.SetOut(&out)
	rootCmd.SetErr(&errOut)
	rootCmd.SetArgs([]string{"vm", "create"})

	err := rootCmd.Execute()
	if err == nil {
		t.Fatal("Execute() error = nil, want runtime failure")
	}
	if strings.Contains(errOut.String(), "Usage:") {
		t.Fatalf("stderr = %q, want no usage for runtime failure", errOut.String())
	}
}

func TestVMDashboardStartsServerAndPrintsURL(t *testing.T) {
	oldFactory := newVMDashboardServer
	defer func() { newVMDashboardServer = oldFactory }()

	var out bytes.Buffer
	oldOut := vmDashboardCmd.OutOrStdout()
	t.Cleanup(func() { vmDashboardCmd.SetOut(oldOut) })

	started := false
	newVMDashboardServer = func() vmDashboardServer {
		return &fakeVMDashboardServer{
			startFn: func(context.Context) (string, error) {
				started = true
				return "http://127.0.0.1:3847/?bootstrap=test-bootstrap-token", nil
			},
			waitFn: func() error { return nil },
		}
	}

	vmDashboardCmd.SetOut(&out)
	if err := vmDashboardCmd.RunE(vmDashboardCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if !started {
		t.Fatal("dashboard server did not start")
	}
	if got := out.String(); !strings.Contains(got, "http://127.0.0.1:3847/?bootstrap=test-bootstrap-token") {
		t.Fatalf("stdout = %q, want tokenized local dashboard URL", got)
	}
}

func TestVMDashboardWaitsForServerLifecycle(t *testing.T) {
	oldFactory := newVMDashboardServer
	defer func() { newVMDashboardServer = oldFactory }()

	var out bytes.Buffer
	oldOut := vmDashboardCmd.OutOrStdout()
	t.Cleanup(func() { vmDashboardCmd.SetOut(oldOut) })

	waitStarted := make(chan struct{})
	releaseWait := make(chan struct{})
	runDone := make(chan error, 1)
	waitCalled := false

	newVMDashboardServer = func() vmDashboardServer {
		return &fakeVMDashboardServer{
			startFn: func(context.Context) (string, error) {
				return "http://127.0.0.1:3847/?bootstrap=test-bootstrap-token", nil
			},
			waitFn: func() error {
				waitCalled = true
				close(waitStarted)
				<-releaseWait
				return nil
			},
		}
	}

	vmDashboardCmd.SetOut(&out)
	go func() {
		runDone <- vmDashboardCmd.RunE(vmDashboardCmd, nil)
	}()

	select {
	case <-waitStarted:
	case <-time.After(time.Second):
		t.Fatal("Wait() was not invoked")
	}

	select {
	case err := <-runDone:
		t.Fatalf("RunE() returned early with %v, want blocked wait", err)
	case <-time.After(50 * time.Millisecond):
	}

	close(releaseWait)

	select {
	case err := <-runDone:
		if err != nil {
			t.Fatalf("RunE() error = %v", err)
		}
	case <-time.After(time.Second):
		t.Fatal("RunE() did not return after wait was released")
	}

	if !waitCalled {
		t.Fatal("Wait() was not called")
	}
	if got := out.String(); !strings.Contains(got, "http://127.0.0.1:3847/?bootstrap=test-bootstrap-token") {
		t.Fatalf("stdout = %q, want tokenized local dashboard URL", got)
	}
}

func TestVMDashboardReturnsWriteErrorAndClosesServer(t *testing.T) {
	oldFactory := newVMDashboardServer
	defer func() { newVMDashboardServer = oldFactory }()

	oldOut := vmDashboardCmd.OutOrStdout()
	t.Cleanup(func() { vmDashboardCmd.SetOut(oldOut) })

	writeErr := errors.New("broken pipe")
	closed := false
	waitCalled := false

	newVMDashboardServer = func() vmDashboardServer {
		return &fakeVMDashboardServer{
			startFn: func(context.Context) (string, error) {
				return "http://127.0.0.1:3847/?bootstrap=test-bootstrap-token", nil
			},
			waitFn: func() error {
				waitCalled = true
				return nil
			},
			closeFn: func() error {
				closed = true
				return nil
			},
		}
	}

	vmDashboardCmd.SetOut(errWriter{err: writeErr})

	err := vmDashboardCmd.RunE(vmDashboardCmd, nil)
	if !errors.Is(err, writeErr) {
		t.Fatalf("RunE() error = %v, want %v", err, writeErr)
	}
	if !closed {
		t.Fatal("server was not closed after URL write failure")
	}
	if waitCalled {
		t.Fatal("Wait() was called after URL write failure")
	}
}

func TestVMListGroupsMultipassAndBYOVM(t *testing.T) {
	oldFactory := newVMManager
	oldSandboxStoreFactory := newSandboxStore
	defer func() {
		newVMManager = oldFactory
		newSandboxStore = oldSandboxStoreFactory
	}()

	newVMManager = func() vmManager {
		return &fakeVMManager{
			listFn: func(context.Context) ([]vm.Record, error) {
				return []vm.Record{
					{ID: "m1", Kind: vm.KindMultipass, DisplayName: "mp-alpha", Address: "10.0.0.5", Username: "ubuntu", Status: vm.StatusReady, NOCAServicesVersion: "0.0.61"},
					{ID: "b1", Kind: vm.KindBYOVM, DisplayName: "byo-alpha", Address: "10.0.0.9", Username: "ubuntu", Status: vm.StatusStopped, NOCAServicesVersion: "0.0.60"},
				}, nil
			},
		}
	}
	newSandboxStore = func() *sandbox.Store {
		return sandbox.NewStore(filepath.Join(t.TempDir(), "sandboxes.yaml"))
	}

	var out bytes.Buffer
	oldOut := vmListCmd.OutOrStdout()
	t.Cleanup(func() { vmListCmd.SetOut(oldOut) })
	vmListCmd.SetOut(&out)
	vmListCmd.SetErr(&out)
	if err := vmListCmd.RunE(vmListCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}

	got := out.String()
	for _, want := range []string{"Multipass", "BYOVM", "SERVICES_VERSION", "mp-alpha", "byo-alpha", "10.0.0.5", "10.0.0.9", "0.0.61", "0.0.60"} {
		if !strings.Contains(got, want) {
			t.Fatalf("output missing %q:\n%s", want, got)
		}
	}
}

func TestVMListDerivesLinkedSandboxFromSandboxRegistry(t *testing.T) {
	oldFactory := newVMManager
	oldSandboxStoreFactory := newSandboxStore
	defer func() {
		newVMManager = oldFactory
		newSandboxStore = oldSandboxStoreFactory
	}()

	newVMManager = func() vmManager {
		return &fakeVMManager{
			listFn: func(context.Context) ([]vm.Record, error) {
				return []vm.Record{
					{ID: "vm-alpha", Kind: vm.KindMultipass, DisplayName: "vm-alpha", Address: "10.0.0.5", Username: "ubuntu", Status: vm.StatusReady},
				}, nil
			},
		}
	}

	sandboxPath := filepath.Join(t.TempDir(), "sandboxes.yaml")
	sandboxStore := sandbox.NewStore(sandboxPath)
	if err := sandboxStore.UpsertSandbox(sandbox.Record{ID: "sbx-1", LinkedVM: "vm-alpha", LinkedVMHost: "10.0.0.5"}); err != nil {
		t.Fatalf("UpsertSandbox() error = %v", err)
	}
	newSandboxStore = func() *sandbox.Store { return sandbox.NewStore(sandboxPath) }

	var out bytes.Buffer
	oldOut := vmListCmd.OutOrStdout()
	t.Cleanup(func() { vmListCmd.SetOut(oldOut) })
	vmListCmd.SetOut(&out)
	vmListCmd.SetErr(&out)
	if err := vmListCmd.RunE(vmListCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}

	if got := out.String(); !strings.Contains(got, "sbx-1") {
		t.Fatalf("output = %q, want derived linked sandbox", got)
	}
}

func TestVMListJSONIncludesLinkedSandbox(t *testing.T) {
	oldFactory := newVMManager
	oldSandboxStoreFactory := newSandboxStore
	oldOutput := output
	defer func() {
		newVMManager = oldFactory
		newSandboxStore = oldSandboxStoreFactory
		output = oldOutput
	}()

	newVMManager = func() vmManager {
		return &fakeVMManager{
			listFn: func(context.Context) ([]vm.Record, error) {
				return []vm.Record{
					{ID: "vm-alpha", Kind: vm.KindMultipass, DisplayName: "vm-alpha", Address: "10.0.0.5", Username: "ubuntu", Status: vm.StatusReady},
				}, nil
			},
		}
	}

	sandboxPath := filepath.Join(t.TempDir(), "sandboxes.yaml")
	sandboxStore := sandbox.NewStore(sandboxPath)
	if err := sandboxStore.UpsertSandbox(sandbox.Record{ID: "sbx-1", LinkedVM: "vm-alpha", LinkedVMHost: "10.0.0.5"}); err != nil {
		t.Fatalf("UpsertSandbox() error = %v", err)
	}
	newSandboxStore = func() *sandbox.Store { return sandbox.NewStore(sandboxPath) }

	output = "json"
	var out bytes.Buffer
	oldOut := vmListCmd.OutOrStdout()
	t.Cleanup(func() { vmListCmd.SetOut(oldOut) })
	vmListCmd.SetOut(&out)
	vmListCmd.SetErr(&out)
	if err := vmListCmd.RunE(vmListCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}

	var payload struct {
		VMs []struct {
			ID            string `json:"id"`
			LinkedSandbox string `json:"linked_sandbox"`
		} `json:"vms"`
	}
	if err := json.Unmarshal(out.Bytes(), &payload); err != nil {
		t.Fatalf("json.Unmarshal() error = %v; body=%s", err, out.String())
	}
	if len(payload.VMs) != 1 {
		t.Fatalf("vms = %#v, want one record", payload.VMs)
	}
	if payload.VMs[0].ID != "vm-alpha" || payload.VMs[0].LinkedSandbox != "sbx-1" {
		t.Fatalf("vm json = %#v, want id=vm-alpha linked_sandbox=sbx-1", payload.VMs[0])
	}
}

func TestVMAddUsesPrompterAndDelegatesToManager(t *testing.T) {
	oldManagerFactory := newVMManager
	oldPrompterFactory := newVMPrompter
	defer func() {
		newVMManager = oldManagerFactory
		newVMPrompter = oldPrompterFactory
	}()

	viper.Set("noca_services_version", "0.0.60")
	t.Cleanup(func() { viper.Set("noca_services_version", "") })

	want := vm.AddOptions{
		Kind:                vm.KindBYOVM,
		DisplayName:         "byovm-one",
		Address:             "10.0.0.20",
		Port:                2222,
		Username:            "ubuntu",
		Password:            "secret",
		OS:                  "ubuntu-24.04",
		InstanceName:        "",
		NOCAServicesVersion: "0.0.60",
	}
	newVMPrompter = func(in io.Reader, out io.Writer) vmPrompter {
		return fakeVMPrompter{opts: want}
	}

	var got vm.AddOptions
	var out bytes.Buffer
	oldOut := vmAddCmd.OutOrStdout()
	t.Cleanup(func() { vmAddCmd.SetOut(oldOut) })
	vmAddCmd.SetOut(&out)
	newVMManager = func() vmManager {
		return &fakeVMManager{
			addFn: func(ctx context.Context, opts vm.AddOptions) (vm.Record, error) {
				got = opts
				return vm.Record{
					DisplayName:         opts.DisplayName,
					Address:             opts.Address,
					ServicePlatform:     "windows",
					NOCAServicesVersion: "0.0.60",
					Status:              vm.StatusReady,
				}, nil
			},
		}
	}

	if err := vmAddCmd.RunE(vmAddCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if got.Kind != want.Kind {
		t.Fatalf("Add() Kind = %q, want %q", got.Kind, want.Kind)
	}
	if got.DisplayName != want.DisplayName {
		t.Fatalf("Add() DisplayName = %q, want %q", got.DisplayName, want.DisplayName)
	}
	if got.Address != want.Address {
		t.Fatalf("Add() Address = %q, want %q", got.Address, want.Address)
	}
	if got.Port != want.Port {
		t.Fatalf("Add() Port = %d, want %d", got.Port, want.Port)
	}
	if got.Username != want.Username {
		t.Fatalf("Add() Username = %q, want %q", got.Username, want.Username)
	}
	if got.Password != want.Password {
		t.Fatalf("Add() Password = %q, want %q", got.Password, want.Password)
	}
	if got.OS != want.OS {
		t.Fatalf("Add() OS = %q, want %q", got.OS, want.OS)
	}
	if got.InstanceName != want.InstanceName {
		t.Fatalf("Add() InstanceName = %q, want %q", got.InstanceName, want.InstanceName)
	}
	if got.NOCAServicesVersion != want.NOCAServicesVersion {
		t.Fatalf("Add() NOCAServicesVersion = %q, want %q", got.NOCAServicesVersion, want.NOCAServicesVersion)
	}
	output := out.String()
	for _, want := range []string{
		"VM registered successfully",
		"NAME       HOST       PLATFORM  SERVICES_VERSION  STATUS",
		"byovm-one  10.0.0.20  windows   0.0.60            ready",
		"Link a sandbox with: noca sandbox link <sandbox-name> byovm-one",
	} {
		if !strings.Contains(output, want) {
			t.Fatalf("output = %q, want %q", output, want)
		}
	}
}

func TestVMAddPassesConfiguredNOCAServicesVersionToManager(t *testing.T) {
	oldManagerFactory := newVMManager
	oldPrompterFactory := newVMPrompter
	defer func() {
		newVMManager = oldManagerFactory
		newVMPrompter = oldPrompterFactory
	}()

	viper.Set("noca_services_version", "0.0.60")
	t.Cleanup(func() { viper.Set("noca_services_version", "") })

	newVMPrompter = func(in io.Reader, out io.Writer) vmPrompter {
		return fakeVMPrompter{opts: vm.AddOptions{
			Kind:        vm.KindBYOVM,
			DisplayName: "byovm-one",
			Address:     "10.0.0.20",
			Port:        22,
			Username:    "ubuntu",
			Password:    "secret",
			OS:          "ubuntu-24.04",
		}}
	}

	var got vm.AddOptions
	var out bytes.Buffer
	oldOut := vmAddCmd.OutOrStdout()
	t.Cleanup(func() { vmAddCmd.SetOut(oldOut) })
	vmAddCmd.SetOut(&out)
	newVMManager = func() vmManager {
		return &fakeVMManager{
			addFn: func(ctx context.Context, opts vm.AddOptions) (vm.Record, error) {
				got = opts
				return vm.Record{DisplayName: opts.DisplayName, Address: opts.Address}, nil
			},
		}
	}

	if err := vmAddCmd.RunE(vmAddCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if got.NOCAServicesVersion != "0.0.60" {
		t.Fatalf("Add() NOCAServicesVersion = %q, want 0.0.60", got.NOCAServicesVersion)
	}
}

func TestVMAddServiceTagFlagOverridesConfiguredServicesVersion(t *testing.T) {
	oldManagerFactory := newVMManager
	oldPrompterFactory := newVMPrompter
	defer func() {
		newVMManager = oldManagerFactory
		newVMPrompter = oldPrompterFactory
	}()
	t.Cleanup(func() { resetVMAddFlags(t) })

	viper.Set("noca_services_version", "0.0.60")
	t.Cleanup(func() { viper.Set("noca_services_version", "") })
	if err := vmAddCmd.Flags().Set("service-tag", "v0.0.6"); err != nil {
		t.Fatalf("set --service-tag: %v", err)
	}
	newVMPrompter = func(in io.Reader, out io.Writer) vmPrompter {
		return fakeVMPrompter{opts: vm.AddOptions{
			Kind:        vm.KindBYOVM,
			DisplayName: "byovm-one",
			Address:     "10.0.0.20",
			Port:        22,
			Username:    "ubuntu",
			Password:    "secret",
			OS:          "ubuntu-24.04",
		}}
	}

	var got vm.AddOptions
	var out bytes.Buffer
	oldOut := vmAddCmd.OutOrStdout()
	t.Cleanup(func() { vmAddCmd.SetOut(oldOut) })
	vmAddCmd.SetOut(&out)
	newVMManager = func() vmManager {
		return &fakeVMManager{
			addFn: func(ctx context.Context, opts vm.AddOptions) (vm.Record, error) {
				got = opts
				return vm.Record{DisplayName: opts.DisplayName, Address: opts.Address}, nil
			},
		}
	}

	if err := vmAddCmd.RunE(vmAddCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if got.NOCAServicesVersion != "0.0.6" {
		t.Fatalf("Add() NOCAServicesVersion = %q, want 0.0.6", got.NOCAServicesVersion)
	}
}

func TestNewVMManagerUsesConfiguredServicePackageEndpoints(t *testing.T) {
	t.Setenv("AWS_ENV", "1")
	t.Setenv(servicePackageS3URIEnv, "")
	viper.Set("service_release_api_url", " https://packages.example/releases ")
	viper.Set("service_package_s3_base_uri", " s3://packages-example/services ")
	t.Cleanup(func() {
		viper.Set("service_release_api_url", "")
		viper.Set("service_package_s3_base_uri", "")
	})
	manager, ok := newVMManager().(*vm.Manager)
	if !ok {
		t.Fatalf("newVMManager() = %T", newVMManager())
	}
	packages, ok := manager.ServicePackages.(vm.ServicePackageManager)
	if !ok {
		t.Fatalf("ServicePackages = %T", manager.ServicePackages)
	}
	if packages.ReleaseAPIURL != "https://packages.example/releases" {
		t.Fatalf("ReleaseAPIURL = %q", packages.ReleaseAPIURL)
	}
	if !packages.AWS || packages.S3BaseURI != "s3://packages-example/services" {
		t.Fatalf("AWS configuration = %+v", packages)
	}
	if packages.HTTPClient == nil || packages.HTTPClient.Timeout != vm.ServicePackageHTTPTimeout {
		t.Fatalf("HTTPClient timeout = %v", packages.HTTPClient)
	}
}

func TestNewVMManagerResetsSandboxThroughManagedManifestScope(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	stubManagedGatewayManifest(t)
	if err := sandbox.NewStore(config.SandboxesPath()).UpsertSandbox(sandbox.Record{ID: "sbx-linked", AgentRuntime: sandboxpkg.RuntimeNative, Mode: "managed", Workspace: "other", LinkedVM: "vm-alpha", LinkedVMHost: "10.0.0.10"}); err != nil {
		t.Fatal(err)
	}
	originalResolve := resolveGatewayRuntime
	t.Cleanup(func() { resolveGatewayRuntime = originalResolve })
	fake := &fakeGatewayRuntime{runFn: func(args []string) (openshell.Result, error) {
		if strings.Contains(strings.Join(args, " "), "policy get") {
			return openshell.Result{Stdout: "version: 1\nnetwork_policies: {}\n"}, nil
		}
		return openshell.Result{Stdout: "base_host = \"services-vm\"\n"}, nil
	}}
	resolveGatewayRuntime = func(io.Writer) (gatewayCommandRunner, error) { return fake, nil }
	manager, ok := newVMManager().(*vm.Manager)
	if !ok {
		t.Fatalf("newVMManager() = %T", newVMManager())
	}
	// This fixture checks gateway scoping with the legacy config-rewrite transport.
	manager.Store = vm.NewFileStore(config.VMsPath())
	if err := manager.Store.Upsert(vm.Record{ID: "vm-alpha", Address: "10.0.0.10", ServiceTransport: vm.ServiceTransportHTTPS}); err != nil {
		t.Fatal(err)
	}
	if err := manager.UnlinkSandbox(t.Context(), "sbx-linked"); err != nil {
		t.Fatal(err)
	}
	wantPrefix := []string{"--gateway", "noca-test", "--gateway-endpoint", "https://127.0.0.1:8080", "--workspace", "other"}
	if len(fake.argsHistory) == 0 {
		t.Fatal("OpenShell was not called")
	}
	for _, args := range fake.argsHistory {
		if len(args) < len(wantPrefix) || strings.Join(args[:len(wantPrefix)], "\x00") != strings.Join(wantPrefix, "\x00") {
			t.Fatalf("unscoped VM cleanup call = %#v", args)
		}
	}
}

func TestVMRemovalUnlinksConfigAndPolicyForEveryRuntime(t *testing.T) {
	for _, agentRuntime := range []string{sandboxpkg.RuntimeNative, "lite", sandboxpkg.RuntimeCodex} {
		for _, operation := range []string{"remove", "destroy", "policy failure"} {
			t.Run(agentRuntime+"/"+operation, func(t *testing.T) {
				manager, runtime := vmRemovalFixture(t, agentRuntime, operation == "policy failure")
				var err error
				if operation == "destroy" {
					err = manager.Destroy(t.Context(), "vm-a")
				} else {
					err = manager.Remove(t.Context(), "vm-a")
				}
				assertVMRemoval(t, manager, runtime, err)
			})
		}
	}
}

type vmRemovalRuntime struct {
	path, policy, oldPolicy string
	failPolicy, failed      bool
	primary                 error
}

func (r *vmRemovalRuntime) run(args []string) (openshell.Result, error) {
	if i := slices.Index(args, "policy"); i >= 0 {
		if args[i+1] == "get" {
			return openshell.Result{Stdout: r.policy}, nil
		}
		data, err := os.ReadFile(args[slices.Index(args, "--policy")+1])
		if err != nil {
			return openshell.Result{}, err
		}
		r.policy = string(data)
		if r.failPolicy && !r.failed {
			r.failed = true
			return openshell.Result{}, r.primary
		}
		return openshell.Result{}, nil
	}
	if slices.Contains(args, "upload") {
		return openshell.Result{}, nil
	}
	script := strings.ReplaceAll(args[len(args)-1], sandboxcfg.ConfigPath, r.path)
	out, err := exec.Command("sh", "-c", script).CombinedOutput()
	return openshell.Result{Stdout: string(out)}, err
}

func vmRemovalFixture(t *testing.T, agentRuntime string, failPolicy bool) (*vm.Manager, *vmRemovalRuntime) {
	t.Helper()
	t.Setenv("HOME", t.TempDir())
	stubManagedGatewayManifest(t)
	lite := agentRuntime == "lite"
	if lite {
		agentRuntime = sandboxpkg.RuntimeNative
	}
	store := sandbox.NewStore(config.SandboxesPath())
	if err := store.UpsertSandbox(sandbox.Record{ID: "linked", Mode: "managed", AgentRuntime: agentRuntime, Lite: lite, LinkedVM: "vm-a", LinkedVMHost: "10.0.0.10", LinkedAt: time.Now()}); err != nil {
		t.Fatal(err)
	}
	files, err := sandboxpkg.EmbeddedFiles(sandboxpkg.PackageConfig{AgentRuntime: agentRuntime})
	if err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "config.toml")
	caKey := "ca_file"
	linked := strings.Replace(files["config.toml"], `base_host = "services-vm"`, "base_host = \"10.0.0.10\"\nauth_header = \"Authorization\"\nauth_token = \"secret\"\n"+caKey+" = \""+sandboxcfg.ServiceTLSCAPath+"\"", 1)
	if err := os.WriteFile(path, []byte(linked), 0o640); err != nil {
		t.Fatal(err)
	}
	policy := "version: 1\nnetwork_policies:\n  noca_vm_services:\n    endpoints:\n      - host: 10.0.0.10\n        port: 8000\n  noca_router:\n    endpoints:\n      - host: host.openshell.internal\n        port: 8090\n  custom:\n    endpoints:\n      - host: example.com\n        port: 443\n"
	runtime := &vmRemovalRuntime{path: path, policy: policy, oldPolicy: policy, failPolicy: failPolicy, primary: errors.New("policy activation failed")}
	fake := &fakeGatewayRuntime{runFn: runtime.run}
	originalResolve := resolveGatewayRuntime
	t.Cleanup(func() { resolveGatewayRuntime = originalResolve })
	resolveGatewayRuntime = func(io.Writer) (gatewayCommandRunner, error) { return fake, nil }
	manager := newVMManager().(*vm.Manager)
	// The shell fixture exercises plaintext config rollback, not secure stdin delivery.
	manager.Store = vm.NewFileStore(config.VMsPath())
	if err := manager.Store.Upsert(vm.Record{ID: "vm-a", Kind: vm.KindBYOVM, Address: "10.0.0.10", ServiceTransport: vm.ServiceTransportHTTPS, ServiceAuthToken: "secret"}); err != nil {
		t.Fatal(err)
	}
	return manager, runtime
}

func assertVMRemoval(t *testing.T, manager *vm.Manager, runtime *vmRemovalRuntime, removalErr error) {
	t.Helper()
	data, err := os.ReadFile(runtime.path)
	if err != nil {
		t.Fatal(err)
	}
	record, err := sandbox.NewStore(config.SandboxesPath()).GetSandbox("linked")
	if err != nil {
		t.Fatal(err)
	}
	_, vmErr := manager.Store.Get("vm-a")
	if runtime.failPolicy {
		if !errors.Is(removalErr, runtime.primary) || vmErr != nil || record.LinkedVM != "vm-a" || runtime.policy != runtime.oldPolicy || !strings.Contains(string(data), `base_host = "10.0.0.10"`) || !strings.Contains(string(data), `auth_token = "secret"`) {
			t.Fatalf("failed removal did not recover: err=%v, vm=%v, record=%+v, config=%s, policy=%s", removalErr, vmErr, record, data, runtime.policy)
		}
		return
	}
	if removalErr != nil || vmErr == nil || record.LinkedVM != "" || record.LinkedVMHost != "" || !record.LinkedAt.IsZero() {
		t.Fatalf("incomplete removal: err=%v, vm=%v, record=%+v", removalErr, vmErr, record)
	}
	assertRemovedVMConfigAndPolicy(t, string(data), runtime.policy)
}

func assertRemovedVMConfigAndPolicy(t *testing.T, data, policy string) {
	t.Helper()
	for _, stale := range []string{"10.0.0.10", "auth_token", "auth_header", "ca_file"} {
		if strings.Contains(data, stale) {
			t.Fatalf("retained %s in config: %s", stale, data)
		}
	}
	if !strings.Contains(data, `base_host = "services-vm"`) || !strings.Contains(data, "http://host.openshell.internal:8090/v1") {
		t.Fatalf("wrong service/inference configuration: %s", data)
	}
	var parsed struct {
		NetworkPolicies map[string]any `yaml:"network_policies"`
	}
	if err := yaml.Unmarshal([]byte(policy), &parsed); err != nil {
		t.Fatal(err)
	}
	if len(parsed.NetworkPolicies) != 2 || parsed.NetworkPolicies["noca_router"] == nil || parsed.NetworkPolicies["custom"] == nil {
		t.Fatalf("wrong remaining policy: %s", policy)
	}
}

func TestNewVMManagerDefaultsServicePackageEndpointsWhenUnset(t *testing.T) {
	t.Setenv("AWS_ENV", "")
	t.Setenv(servicePackageS3URIEnv, "")
	viper.Set("service_release_api_url", " ")
	viper.Set("service_package_s3_base_uri", " ")
	t.Cleanup(func() {
		viper.Set("service_release_api_url", "")
		viper.Set("service_package_s3_base_uri", "")
	})
	manager, ok := newVMManager().(*vm.Manager)
	if !ok {
		t.Fatalf("newVMManager() = %T", newVMManager())
	}
	packages, ok := manager.ServicePackages.(vm.ServicePackageManager)
	if !ok {
		t.Fatalf("ServicePackages = %T", manager.ServicePackages)
	}
	if packages.ReleaseAPIURL != defaultServiceReleaseAPIURL {
		t.Fatalf("ReleaseAPIURL = %q, want %q", packages.ReleaseAPIURL, defaultServiceReleaseAPIURL)
	}
	if packages.AWS || packages.S3BaseURI != defaultServicePackageS3URI {
		t.Fatalf("AWS configuration = %+v", packages)
	}
}

func TestVMAddPrintsProgressToStderrWithoutVerbose(t *testing.T) {
	oldManagerFactory := newVMManager
	oldPrompterFactory := newVMPrompter
	oldVerbose := verbose
	defer func() {
		newVMManager = oldManagerFactory
		newVMPrompter = oldPrompterFactory
		verbose = oldVerbose
	}()

	verbose = false
	viper.Set("noca_services_version", "0.0.60")
	t.Cleanup(func() { viper.Set("noca_services_version", "") })
	newVMPrompter = func(in io.Reader, out io.Writer) vmPrompter {
		return fakeVMPrompter{opts: vm.AddOptions{
			Kind:        vm.KindBYOVM,
			DisplayName: "byovm-one",
			Address:     "10.0.0.20",
			Port:        22,
			Username:    "ubuntu",
			Password:    "secret",
		}}
	}

	var out bytes.Buffer
	var errOut bytes.Buffer
	oldOut := vmAddCmd.OutOrStdout()
	oldErr := vmAddCmd.ErrOrStderr()
	t.Cleanup(func() {
		vmAddCmd.SetOut(oldOut)
		vmAddCmd.SetErr(oldErr)
	})
	vmAddCmd.SetOut(&out)
	vmAddCmd.SetErr(&errOut)
	newVMManager = func() vmManager {
		return &fakeVMManager{
			addFn: func(ctx context.Context, opts vm.AddOptions) (vm.Record, error) {
				if opts.Progress == nil {
					t.Fatal("Add() Progress = nil, want default progress callback")
				}
				if opts.Verbose {
					t.Fatal("Add() Verbose = true, want false without -v")
				}
				opts.Progress("[1/5] Validating SSH connectivity to 10.0.0.20:22")
				return vm.Record{
					DisplayName:         opts.DisplayName,
					Address:             opts.Address,
					ServicePlatform:     "windows",
					NOCAServicesVersion: "0.0.60",
					Status:              vm.StatusReady,
				}, nil
			},
		}
	}

	if err := vmAddCmd.RunE(vmAddCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if stderr := errOut.String(); !strings.Contains(stderr, "[1/5] Validating SSH connectivity to 10.0.0.20:22") {
		t.Fatalf("stderr = %q, want default progress", stderr)
	}
	if stdout := out.String(); !strings.Contains(stdout, "VM registered successfully") {
		t.Fatalf("stdout = %q, want final summary", stdout)
	}
}

func TestVMAddVerbosePrintsProgressToStderr(t *testing.T) {
	oldManagerFactory := newVMManager
	oldPrompterFactory := newVMPrompter
	oldVerbose := verbose
	defer func() {
		newVMManager = oldManagerFactory
		newVMPrompter = oldPrompterFactory
		verbose = oldVerbose
	}()

	verbose = true
	viper.Set("noca_services_version", "0.0.60")
	t.Cleanup(func() { viper.Set("noca_services_version", "") })
	newVMPrompter = func(in io.Reader, out io.Writer) vmPrompter {
		return fakeVMPrompter{opts: vm.AddOptions{
			Kind:        vm.KindBYOVM,
			DisplayName: "byovm-one",
			Address:     "10.0.0.20",
			Port:        22,
			Username:    "ubuntu",
			Password:    "secret",
		}}
	}

	var out bytes.Buffer
	var errOut bytes.Buffer
	oldOut := vmAddCmd.OutOrStdout()
	oldErr := vmAddCmd.ErrOrStderr()
	t.Cleanup(func() {
		vmAddCmd.SetOut(oldOut)
		vmAddCmd.SetErr(oldErr)
	})
	vmAddCmd.SetOut(&out)
	vmAddCmd.SetErr(&errOut)
	newVMManager = func() vmManager {
		return &fakeVMManager{
			addFn: func(ctx context.Context, opts vm.AddOptions) (vm.Record, error) {
				if opts.Progress == nil {
					t.Fatal("Add() Progress = nil, want verbose progress callback")
				}
				if !opts.Verbose {
					t.Fatal("Add() Verbose = false, want true with -v")
				}
				opts.Progress("[2/5] Detecting target platform over SSH")
				opts.Progress("  [detail] Service package cache path: /tmp/noca-services.zip")
				opts.Progress("[OK] Target platform detected: windows")
				return vm.Record{
					DisplayName:         opts.DisplayName,
					Address:             opts.Address,
					ServicePlatform:     "windows",
					NOCAServicesVersion: "0.0.60",
					Status:              vm.StatusReady,
				}, nil
			},
		}
	}

	if err := vmAddCmd.RunE(vmAddCmd, nil); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	stderr := errOut.String()
	for _, want := range []string{
		"[2/5] Detecting target platform over SSH",
		"  [detail] Service package cache path: /tmp/noca-services.zip",
		"[OK] Target platform detected: windows",
	} {
		if !strings.Contains(stderr, want) {
			t.Fatalf("stderr = %q, want %q", stderr, want)
		}
	}
}

func TestVMCredentialsPrintsStoredCredentials(t *testing.T) {
	oldVMStoreFactory := newVMStore
	defer func() { newVMStore = oldVMStoreFactory }()

	vmPath := filepath.Join(t.TempDir(), "vms.yaml")
	vmStore := vm.NewFileStore(vmPath)
	if err := vmStore.Upsert(vm.Record{
		ID:               "vm-alpha",
		Kind:             vm.KindMultipass,
		DisplayName:      "vm-alpha",
		Address:          "192.168.64.8",
		Port:             22,
		Username:         "ubuntu",
		Password:         "ssh-secret",
		ServiceAuthToken: "service-token",
		DesktopType:      "vnc",
		DesktopHost:      "192.168.64.8",
		DesktopPort:      5901,
		DesktopPassword:  "vnc-secret",
		DesktopWebURL:    "http://127.0.0.1:16436/vnc.html?autoconnect=true&resize=scale",
	}); err != nil {
		t.Fatalf("Upsert() error = %v", err)
	}
	newVMStore = func() *vm.Store { return vm.NewFileStore(vmPath) }

	var out bytes.Buffer
	oldOut := vmCredentialsCmd.OutOrStdout()
	t.Cleanup(func() { vmCredentialsCmd.SetOut(oldOut) })
	vmCredentialsCmd.SetOut(&out)

	if err := vmCredentialsCmd.RunE(vmCredentialsCmd, []string{"vm-alpha"}); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	for _, want := range []string{
		"NAME", "vm-alpha",
		"KIND", "multipass",
		"SSH", "ubuntu@192.168.64.8:22",
		"SSH_PASSWORD", "ssh-secret",
		"SERVICE_AUTH_TOKEN", "service-token",
		"VNC", "192.168.64.8:5901",
		"VNC_PASSWORD", "vnc-secret",
		"NOVNC", "http://127.0.0.1:16436/vnc.html?autoconnect=true&resize=scale",
		"NOVNC_TUNNEL", "noca vm tunnel vm-alpha --local-port 16436",
	} {
		if !strings.Contains(out.String(), want) {
			t.Fatalf("stdout = %q, want %q", out.String(), want)
		}
	}
}

func TestVMCredentialsRendersMissingDesktopMetadataAsDash(t *testing.T) {
	oldVMStoreFactory := newVMStore
	defer func() { newVMStore = oldVMStoreFactory }()

	vmPath := filepath.Join(t.TempDir(), "vms.yaml")
	vmStore := vm.NewFileStore(vmPath)
	if err := vmStore.Upsert(vm.Record{
		ID:          "vm-alpha",
		Kind:        vm.KindBYOVM,
		DisplayName: "vm-alpha",
		Address:     "10.0.0.20",
		Port:        22,
		Username:    "ubuntu",
		Password:    "ssh-secret",
	}); err != nil {
		t.Fatalf("Upsert() error = %v", err)
	}
	newVMStore = func() *vm.Store { return vm.NewFileStore(vmPath) }

	var out bytes.Buffer
	oldOut := vmCredentialsCmd.OutOrStdout()
	t.Cleanup(func() { vmCredentialsCmd.SetOut(oldOut) })
	vmCredentialsCmd.SetOut(&out)

	if err := vmCredentialsCmd.RunE(vmCredentialsCmd, []string{"vm-alpha"}); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	for _, want := range []string{
		"SERVICE_AUTH_TOKEN  -",
		"VNC                 -",
		"VNC_PASSWORD        -",
		"NOVNC               -",
		"NOVNC_TUNNEL        -",
	} {
		if !containsTabwriterRow(out.String(), want) {
			t.Fatalf("stdout = %q, want %q", out.String(), want)
		}
	}
}

func TestVMJSONOmitsServiceAuthToken(t *testing.T) {
	payload, err := json.Marshal(newVMActionJSON(vm.Record{
		ID:               "vm-alpha",
		Kind:             vm.KindBYOVM,
		DisplayName:      "vm-alpha",
		Address:          "10.0.0.10",
		Port:             22,
		Username:         "ubuntu",
		ServiceAuthToken: "service-token",
		Status:           vm.StatusReady,
	}))
	if err != nil {
		t.Fatalf("Marshal() error = %v", err)
	}
	if strings.Contains(string(payload), "service-token") || strings.Contains(string(payload), "service_auth_token") || strings.Contains(string(payload), "auth_token") {
		t.Fatalf("JSON leaked service auth token: %s", payload)
	}
}

func TestVMCredentialsReturnsNotFound(t *testing.T) {
	oldVMStoreFactory := newVMStore
	defer func() { newVMStore = oldVMStoreFactory }()

	vmPath := filepath.Join(t.TempDir(), "vms.yaml")
	newVMStore = func() *vm.Store { return vm.NewFileStore(vmPath) }

	err := vmCredentialsCmd.RunE(vmCredentialsCmd, []string{"missing"})
	if err == nil {
		t.Fatal("RunE() error = nil, want not found")
	}
	if !strings.Contains(err.Error(), `vm "missing" was not found`) {
		t.Fatalf("RunE() error = %q, want not found", err)
	}
}

func TestVMRemoveDelegatesToManager(t *testing.T) {
	oldFactory := newVMManager
	oldVMStoreFactory := newVMStore
	defer func() {
		newVMManager = oldFactory
		newVMStore = oldVMStoreFactory
	}()

	var gotID string
	newVMManager = func() vmManager {
		return &fakeVMManager{
			removeFn: func(ctx context.Context, id string) error {
				gotID = id
				return nil
			},
		}
	}
	vmPath := filepath.Join(t.TempDir(), "vms.yaml")
	vmStore := vm.NewFileStore(vmPath)
	if err := vmStore.Upsert(vm.Record{ID: "vm-alpha", DisplayName: "vm-alpha", Address: "10.0.0.20", Port: 22}); err != nil {
		t.Fatalf("Upsert() error = %v", err)
	}
	newVMStore = func() *vm.Store { return vm.NewFileStore(vmPath) }

	var out bytes.Buffer
	oldOut := vmRemoveCmd.OutOrStdout()
	t.Cleanup(func() { vmRemoveCmd.SetOut(oldOut) })
	vmRemoveCmd.SetOut(&out)

	if err := vmRemoveCmd.RunE(vmRemoveCmd, []string{"vm-alpha"}); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if gotID != "vm-alpha" {
		t.Fatalf("Remove() id = %q, want vm-alpha", gotID)
	}
	if got := out.String(); !strings.Contains(got, "Removed VM vm-alpha at 10.0.0.20") {
		t.Fatalf("stdout = %q, want remove confirmation", got)
	}
}

func TestVMDestroyDelegatesToManager(t *testing.T) {
	oldFactory := newVMManager
	oldVMStoreFactory := newVMStore
	defer func() {
		newVMManager = oldFactory
		newVMStore = oldVMStoreFactory
	}()

	var gotID string
	newVMManager = func() vmManager {
		return &fakeVMManager{
			destroyFn: func(ctx context.Context, id string) error {
				gotID = id
				return nil
			},
		}
	}
	vmPath := filepath.Join(t.TempDir(), "vms.yaml")
	vmStore := vm.NewFileStore(vmPath)
	if err := vmStore.Upsert(vm.Record{ID: "vm-alpha", DisplayName: "vm-alpha", Address: "10.0.0.20", Port: 22}); err != nil {
		t.Fatalf("Upsert() error = %v", err)
	}
	newVMStore = func() *vm.Store { return vm.NewFileStore(vmPath) }

	var out bytes.Buffer
	oldOut := vmDestroyCmd.OutOrStdout()
	t.Cleanup(func() { vmDestroyCmd.SetOut(oldOut) })
	vmDestroyCmd.SetOut(&out)

	if err := vmDestroyCmd.RunE(vmDestroyCmd, []string{"vm-alpha"}); err != nil {
		t.Fatalf("RunE() error = %v", err)
	}
	if gotID != "vm-alpha" {
		t.Fatalf("Destroy() id = %q, want vm-alpha", gotID)
	}
	if got := out.String(); !strings.Contains(got, "Destroyed VM vm-alpha at 10.0.0.20") {
		t.Fatalf("stdout = %q, want destroy confirmation", got)
	}
}

type fakeVMManager struct {
	createFn          func(context.Context, vm.CreateOptions) (vm.Record, error)
	addFn             func(context.Context, vm.AddOptions) (vm.Record, error)
	listFn            func(context.Context) ([]vm.Record, error)
	servicesStatusFn  func(context.Context, string) (vm.ServiceLifecycleStatus, error)
	servicesStartFn   func(context.Context, string) (vm.ServiceLifecycleStatus, error)
	servicesStopFn    func(context.Context, string) (vm.ServiceLifecycleStatus, error)
	servicesRestartFn func(context.Context, string) (vm.ServiceLifecycleStatus, error)
	removeFn          func(context.Context, string) error
	destroyFn         func(context.Context, string) error
}

func (f *fakeVMManager) Create(ctx context.Context, opts vm.CreateOptions) (vm.Record, error) {
	if f.createFn != nil {
		return f.createFn(ctx, opts)
	}
	return vm.Record{}, nil
}

func (f *fakeVMManager) Add(ctx context.Context, opts vm.AddOptions) (vm.Record, error) {
	if f.addFn != nil {
		return f.addFn(ctx, opts)
	}
	return vm.Record{}, nil
}

type fakeVMPrompter struct {
	opts vm.AddOptions
	err  error
}

func (f fakeVMPrompter) PromptAdd() (vm.AddOptions, error) {
	return f.opts, f.err
}

func (f *fakeVMManager) List(ctx context.Context) ([]vm.Record, error) {
	if f.listFn != nil {
		return f.listFn(ctx)
	}
	return nil, nil
}

func (f *fakeVMManager) ServicesStatus(ctx context.Context, id string) (vm.ServiceLifecycleStatus, error) {
	if f.servicesStatusFn != nil {
		return f.servicesStatusFn(ctx, id)
	}
	return vm.ServiceLifecycleStatus{}, nil
}

func (f *fakeVMManager) ServicesStart(ctx context.Context, id string) (vm.ServiceLifecycleStatus, error) {
	if f.servicesStartFn != nil {
		return f.servicesStartFn(ctx, id)
	}
	return vm.ServiceLifecycleStatus{}, nil
}

func (f *fakeVMManager) ServicesStop(ctx context.Context, id string) (vm.ServiceLifecycleStatus, error) {
	if f.servicesStopFn != nil {
		return f.servicesStopFn(ctx, id)
	}
	return vm.ServiceLifecycleStatus{}, nil
}

func (f *fakeVMManager) ServicesRestart(ctx context.Context, id string) (vm.ServiceLifecycleStatus, error) {
	if f.servicesRestartFn != nil {
		return f.servicesRestartFn(ctx, id)
	}
	return vm.ServiceLifecycleStatus{}, nil
}

func (f *fakeVMManager) Remove(ctx context.Context, id string) error {
	if f.removeFn != nil {
		return f.removeFn(ctx, id)
	}
	return nil
}

func (f *fakeVMManager) Destroy(ctx context.Context, id string) error {
	if f.destroyFn != nil {
		return f.destroyFn(ctx, id)
	}
	return nil
}

type fakeVMDashboardServer struct {
	startFn func(context.Context) (string, error)
	waitFn  func() error
	closeFn func() error
}

func (f *fakeVMDashboardServer) Start(ctx context.Context) (string, error) { return f.startFn(ctx) }
func (f *fakeVMDashboardServer) Wait() error                               { return f.waitFn() }
func (f *fakeVMDashboardServer) Close() error {
	if f.closeFn != nil {
		return f.closeFn()
	}
	return nil
}

type errWriter struct {
	err error
}

func (w errWriter) Write(p []byte) (int, error) {
	return 0, w.err
}

// TestVMAddFromFlagsSkipsPrompterAndEmitsJSON pins the non-interactive
// contract the TUI relies on: when --name is set, vm add must not touch the
// prompter (no TTY in a subprocess), must hand vm.AddOptions built straight
// from flags to vm.Manager.Add, and with --output json must emit a
// decodable vmActionJSON envelope.
func TestVMAddFromFlagsSkipsPrompterAndEmitsJSON(t *testing.T) {
	oldManagerFactory := newVMManager
	oldPrompterFactory := newVMPrompter
	oldOutput := output
	t.Cleanup(func() {
		newVMManager = oldManagerFactory
		newVMPrompter = oldPrompterFactory
		output = oldOutput
		resetVMAddFlags(t)
	})

	newVMPrompter = func(in io.Reader, out io.Writer) vmPrompter {
		t.Fatal("prompter must not be invoked when --name is set")
		return nil
	}

	var got vm.AddOptions
	newVMManager = func() vmManager {
		return &fakeVMManager{
			addFn: func(_ context.Context, opts vm.AddOptions) (vm.Record, error) {
				got = opts
				return vm.Record{
					ID:          "vm-1",
					Kind:        opts.Kind,
					DisplayName: opts.DisplayName,
					Address:     opts.Address,
					Port:        opts.Port,
					Username:    opts.Username,
					OS:          opts.OS,
					Status:      vm.StatusReady,
				}, nil
			},
		}
	}

	var stdout bytes.Buffer
	vmAddCmd.SetOut(&stdout)
	t.Cleanup(func() { vmAddCmd.SetOut(io.Discard) })

	output = "json"
	setVMAddFlags(t, map[string]string{
		"kind":           "byovm",
		"name":           "doc-vm",
		"user":           "test-user",
		"password-stdin": "true",
		"port":           "22",
		"os":             "windows",
		"host":           "192.0.2.10",
	})
	vmAddCmd.SetIn(strings.NewReader("test-password\n"))
	t.Cleanup(func() { vmAddCmd.SetIn(nil) })

	if err := vmAddCmd.RunE(vmAddCmd, nil); err != nil {
		t.Fatalf("RunE: %v", err)
	}

	wantOpts := vm.AddOptions{
		Kind:        vm.KindBYOVM,
		DisplayName: "doc-vm",
		Address:     "192.0.2.10",
		Port:        22,
		Username:    "test-user",
		Password:    "test-password",
		OS:          "windows",
	}
	if got.Kind != wantOpts.Kind || got.DisplayName != wantOpts.DisplayName ||
		got.Address != wantOpts.Address || got.Port != wantOpts.Port ||
		got.Username != wantOpts.Username || got.Password != wantOpts.Password ||
		got.OS != wantOpts.OS || got.InstanceName != "" {
		t.Fatalf("AddOptions = %#v, want %#v", got, wantOpts)
	}

	var decoded vmActionJSON
	if err := json.Unmarshal(stdout.Bytes(), &decoded); err != nil {
		t.Fatalf("decode JSON output: %v; payload=%s", err, stdout.String())
	}
	if decoded.VM.ID != "vm-1" || decoded.VM.DisplayName != "doc-vm" || decoded.VM.Status != string(vm.StatusReady) {
		t.Fatalf("decoded payload = %#v", decoded)
	}
}

func TestVMAddFromFlagsValidatesRequiredFields(t *testing.T) {
	t.Cleanup(func() { resetVMAddFlags(t) })

	if err := vmAddCmd.Flags().Set("kind", "byovm"); err != nil {
		t.Fatalf("set --kind: %v", err)
	}
	if err := vmAddCmd.Flags().Set("host", "192.0.2.10"); err != nil {
		t.Fatalf("set --host: %v", err)
	}

	_, _, err := vmAddOptionsFromFlags(vmAddCmd)
	if err == nil || !strings.Contains(err.Error(), "--name, --user, and --password-stdin are required in non-interactive mode") {
		t.Fatalf("expected missing required fields error, got %v", err)
	}

	if setErr := vmAddCmd.Flags().Set("name", "doc-vm"); setErr != nil {
		t.Fatalf("set --name: %v", setErr)
	}
	_, _, err = vmAddOptionsFromFlags(vmAddCmd)
	if err == nil || !strings.Contains(err.Error(), "--user and --password-stdin are required in non-interactive mode") {
		t.Fatalf("expected missing user/password-stdin error, got %v", err)
	}

	if setErr := vmAddCmd.Flags().Set("user", "test-user"); setErr != nil {
		t.Fatalf("set --user: %v", setErr)
	}
	_, _, err = vmAddOptionsFromFlags(vmAddCmd)
	if err == nil || !strings.Contains(err.Error(), "--password-stdin is required in non-interactive mode") {
		t.Fatalf("expected missing password-stdin error, got %v", err)
	}
}

func TestVMAddFromFlagsValidatesKindSpecificFields(t *testing.T) {
	t.Cleanup(func() { resetVMAddFlags(t) })

	setVMAddFlags(t, map[string]string{
		"kind":           "byovm",
		"name":           "doc-vm",
		"user":           "test-user",
		"password-stdin": "true",
	})
	vmAddCmd.SetIn(strings.NewReader("test-password\n"))
	t.Cleanup(func() { vmAddCmd.SetIn(nil) })

	_, _, err := vmAddOptionsFromFlags(vmAddCmd)
	if err == nil || !strings.Contains(err.Error(), "--host is required when --kind=byovm") {
		t.Fatalf("expected --host error for byovm, got %v", err)
	}

	resetVMAddFlags(t)
	setVMAddFlags(t, map[string]string{
		"kind":           "multipass",
		"name":           "doc-vm",
		"user":           "test-user",
		"password-stdin": "true",
	})
	vmAddCmd.SetIn(strings.NewReader("test-password\n"))

	_, _, err = vmAddOptionsFromFlags(vmAddCmd)
	if err == nil || !strings.Contains(err.Error(), "--instance is required when --kind=multipass") {
		t.Fatalf("expected --instance error for multipass, got %v", err)
	}
}

func TestVMAddFromFlagsBuildsMultipassOptions(t *testing.T) {
	t.Cleanup(func() { resetVMAddFlags(t) })

	setVMAddFlags(t, map[string]string{
		"kind":           "multipass",
		"name":           "local-existing",
		"user":           "ubuntu",
		"password-stdin": "true",
		"port":           "2022",
		"os":             "ubuntu-22.04",
		"instance":       "existing-vm",
	})
	vmAddCmd.SetIn(strings.NewReader("test-password\n"))
	t.Cleanup(func() { vmAddCmd.SetIn(nil) })

	opts, fromFlags, err := vmAddOptionsFromFlags(vmAddCmd)
	if err != nil {
		t.Fatalf("vmAddOptionsFromFlags() error = %v", err)
	}
	if !fromFlags {
		t.Fatal("fromFlags = false, want true")
	}
	want := vm.AddOptions{
		Kind:         vm.KindMultipass,
		DisplayName:  "local-existing",
		Port:         2022,
		Username:     "ubuntu",
		Password:     "test-password",
		OS:           "ubuntu-22.04",
		InstanceName: "existing-vm",
	}
	if opts.Kind != want.Kind || opts.DisplayName != want.DisplayName ||
		opts.Address != "" || opts.Port != want.Port || opts.Username != want.Username ||
		opts.Password != want.Password || opts.OS != want.OS || opts.InstanceName != want.InstanceName {
		t.Fatalf("AddOptions = %#v, want %#v", opts, want)
	}
}

func TestVMAddFromFlagsRejectsLegacyPasswordFlag(t *testing.T) {
	t.Cleanup(func() { resetVMAddFlags(t) })

	setVMAddFlags(t, map[string]string{
		"kind":     "byovm",
		"name":     "doc-vm",
		"user":     "test-user",
		"password": "legacy-secret",
		"host":     "192.0.2.10",
	})

	_, _, err := vmAddOptionsFromFlags(vmAddCmd)
	if err == nil || !strings.Contains(err.Error(), "--password is deprecated; use --password-stdin") {
		t.Fatalf("expected deprecated password error, got %v", err)
	}
}

func TestVMAddFromFlagsRejectsPasswordFlagWithPasswordStdin(t *testing.T) {
	t.Cleanup(func() { resetVMAddFlags(t) })

	setVMAddFlags(t, map[string]string{
		"kind":           "byovm",
		"name":           "doc-vm",
		"user":           "test-user",
		"password":       "legacy-secret",
		"password-stdin": "true",
		"host":           "192.0.2.10",
	})
	vmAddCmd.SetIn(strings.NewReader("stdin-secret\n"))
	t.Cleanup(func() { vmAddCmd.SetIn(nil) })

	_, _, err := vmAddOptionsFromFlags(vmAddCmd)
	if err == nil || !strings.Contains(err.Error(), "use either --password or --password-stdin") {
		t.Fatalf("expected mutually exclusive password error, got %v", err)
	}
}

func TestVMAddFromFlagsPreservesPasswordStdinWhitespace(t *testing.T) {
	t.Cleanup(func() { resetVMAddFlags(t) })

	setVMAddFlags(t, map[string]string{
		"kind":           "byovm",
		"name":           "doc-vm",
		"user":           "test-user",
		"password-stdin": "true",
		"host":           "192.0.2.10",
	})
	vmAddCmd.SetIn(strings.NewReader("  secret with spaces  \r\n"))
	t.Cleanup(func() { vmAddCmd.SetIn(nil) })

	opts, _, err := vmAddOptionsFromFlags(vmAddCmd)
	if err != nil {
		t.Fatalf("vmAddOptionsFromFlags() error = %v", err)
	}
	if opts.Password != "  secret with spaces  " {
		t.Fatalf("Password = %q, want surrounding spaces preserved", opts.Password)
	}
}

func TestVMAddPasswordFlagIsHiddenAndDeprecated(t *testing.T) {
	flag := vmAddCmd.Flags().Lookup("password")
	if flag == nil {
		t.Fatal("--password flag is not registered")
	}
	if !flag.Hidden {
		t.Fatal("--password flag should be hidden from help")
	}
	if flag.Deprecated == "" {
		t.Fatal("--password flag should be marked deprecated")
	}
}

func TestVMAddWithoutNameFallsBackToPrompter(t *testing.T) {
	t.Cleanup(func() { resetVMAddFlags(t) })
	opts, fromFlags, err := vmAddOptionsFromFlags(vmAddCmd)
	if err != nil {
		t.Fatalf("err = %v", err)
	}
	if fromFlags {
		t.Fatalf("fromFlags must be false when no vm add flags are set; opts=%#v", opts)
	}
}

func TestVMAddFromFlagsWithoutNameDoesNotFallBackToPrompter(t *testing.T) {
	t.Cleanup(func() { resetVMAddFlags(t) })
	setVMAddFlags(t, map[string]string{
		"host": "192.0.2.10",
	})

	_, fromFlags, err := vmAddOptionsFromFlags(vmAddCmd)
	if !fromFlags {
		t.Fatal("fromFlags = false, want true when any vm add flag is set")
	}
	if err == nil || !strings.Contains(err.Error(), "--name, --user, and --password-stdin are required in non-interactive mode") {
		t.Fatalf("expected missing required fields error, got %v", err)
	}
}

func resetVMAddFlags(t *testing.T) {
	t.Helper()
	for _, name := range []string{"kind", "name", "user", "password", "password-stdin", "port", "os", "host", "instance", "service-tag"} {
		flag := vmAddCmd.Flags().Lookup(name)
		if flag == nil {
			continue
		}
		if err := flag.Value.Set(flag.DefValue); err != nil {
			t.Fatalf("reset --%s: %v", name, err)
		}
		flag.Changed = false
	}
}

func resetVMCreateFlags(t *testing.T) {
	t.Helper()
	for _, name := range []string{"service-tag"} {
		flag := vmCreateCmd.Flags().Lookup(name)
		if flag == nil {
			continue
		}
		if err := flag.Value.Set(flag.DefValue); err != nil {
			t.Fatalf("reset --%s: %v", name, err)
		}
		flag.Changed = false
	}
}

func containsTabwriterRow(output, want string) bool {
	wantFields := strings.Fields(want)
	for _, line := range strings.Split(output, "\n") {
		if strings.Join(strings.Fields(line), " ") == strings.Join(wantFields, " ") {
			return true
		}
	}
	return false
}

func setVMAddFlags(t *testing.T, values map[string]string) {
	t.Helper()
	for name, value := range values {
		if err := vmAddCmd.Flags().Set(name, value); err != nil {
			t.Fatalf("set --%s: %v", name, err)
		}
	}
}
