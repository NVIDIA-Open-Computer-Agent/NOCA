// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//go:build !windows

package cmd

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"testing"
	"time"

	"github.com/NVIDIA/NOCA/internal/vm"
)

func TestVMServiceInterruptCancelsOperation(t *testing.T) {
	if os.Getenv("NOCA_TEST_SERVICE_INTERRUPT") == "1" {
		newVMManager = func() vmManager {
			return &fakeVMManager{servicesStatusFn: func(ctx context.Context, _ string) (vm.ServiceLifecycleStatus, error) {
				if _, err := fmt.Fprintln(os.Stdout, "ready"); err != nil {
					return vm.ServiceLifecycleStatus{}, fmt.Errorf("signal readiness: %w", err)
				}
				<-ctx.Done()
				return vm.ServiceLifecycleStatus{}, ctx.Err()
			}}
		}
		if err := vmServicesStatusCmd.RunE(vmServicesStatusCmd, []string{"local"}); !errors.Is(err, context.Canceled) {
			t.Fatalf("interrupt error: %v", err)
		}
		return
	}
	executable, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	child := exec.CommandContext(ctx, executable, "-test.run=^TestVMServiceInterruptCancelsOperation$")
	child.Env = append(os.Environ(), "NOCA_TEST_SERVICE_INTERRUPT=1")
	child.Stderr = os.Stderr
	stdout, err := child.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := child.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = child.Process.Kill() }()
	reader := bufio.NewReader(stdout)
	if line, err := reader.ReadString('\n'); err != nil || line != "ready\n" {
		t.Fatalf("readiness=%q error=%v", line, err)
	}
	if err := child.Process.Signal(os.Interrupt); err != nil {
		t.Fatal(err)
	}
	if err := child.Wait(); err != nil {
		t.Fatalf("interrupt killed CLI before cleanup: %v", err)
	}
}
