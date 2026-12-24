// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/signal"
	"syscall"
	"text/tabwriter"

	"github.com/spf13/cobra"

	"github.com/NVIDIA/NOCA/internal/vm"
)

var vmServicesCmd = &cobra.Command{
	Use:   "services",
	Short: "Inspect and control the NOCA service bundle on a VM",
}

var vmServicesStatusCmd = &cobra.Command{
	Use:   "status <name>",
	Short: "Show process ownership and authenticated health for VM services",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		ctx, stop := vmServiceContext(cmd)
		defer stop()
		status, err := newVMManager().ServicesStatus(ctx, args[0])
		return renderVMServicesResult(cmd.OutOrStdout(), status, err)
	},
}

var vmServicesStartCmd = &cobra.Command{
	Use:   "start <name>",
	Short: "Start the active NOCA service bundle without rotating credentials",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		ctx, stop := vmServiceContext(cmd)
		defer stop()
		status, err := newVMManager().ServicesStart(ctx, args[0])
		return renderVMServicesResult(cmd.OutOrStdout(), status, err)
	},
}

var vmServicesStopCmd = &cobra.Command{
	Use:   "stop <name>",
	Short: "Stop only service processes owned by the active NOCA package",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		ctx, stop := vmServiceContext(cmd)
		defer stop()
		status, err := newVMManager().ServicesStop(ctx, args[0])
		return renderVMServicesResult(cmd.OutOrStdout(), status, err)
	},
}

var vmServicesRestartCmd = &cobra.Command{
	Use:   "restart <name>",
	Short: "Safely stop and start VM services without rotating credentials",
	Args:  cobra.ExactArgs(1),
	RunE: func(cmd *cobra.Command, args []string) error {
		ctx, stop := vmServiceContext(cmd)
		defer stop()
		status, err := newVMManager().ServicesRestart(ctx, args[0])
		return renderVMServicesResult(cmd.OutOrStdout(), status, err)
	},
}

// Local commands run in their own process group so cancellation can stop the
// entire operation. Forward terminal interrupts through the context first,
// allowing the operation to reap children and release its locks before exit.
func vmServiceContext(cmd *cobra.Command) (context.Context, context.CancelFunc) {
	ctx := cmd.Context()
	if ctx == nil {
		ctx = context.Background()
	}
	return signal.NotifyContext(ctx, os.Interrupt, syscall.SIGTERM)
}

func renderVMServicesResult(out io.Writer, status vm.ServiceLifecycleStatus, operationErr error) error {
	if wantJSON() {
		if err := writeJSON(out, status); err != nil {
			return err
		}
		return operationErr
	}
	if status.State != "" {
		if err := renderVMServicesStatus(out, status); err != nil {
			return err
		}
	}
	return operationErr
}

func renderVMServicesStatus(out io.Writer, status vm.ServiceLifecycleStatus) error {
	if _, err := fmt.Fprintf(out, "VM %s services: %s\n", valueOrDash(status.VM), status.State); err != nil {
		return err
	}
	if status.Version != "" {
		if _, err := fmt.Fprintf(out, "Version: %s\n", status.Version); err != nil {
			return err
		}
	}
	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	if _, err := fmt.Fprintln(tw, "SERVICE\tPORT\tPID\tLISTENING\tOWNED\tLIVE\tREADY\tDIAGNOSTIC"); err != nil {
		return err
	}
	for _, service := range status.Services {
		pid := "-"
		if service.ProcessID > 0 {
			pid = fmt.Sprintf("%d", service.ProcessID)
		}
		if _, err := fmt.Fprintf(tw, "%s\t%d\t%s\t%t\t%t\t%t\t%t\t%s\n",
			service.Name, service.Port, pid, service.Listening, service.Owned, service.Live, service.Ready, valueOrDash(service.Diagnostic)); err != nil {
			return err
		}
	}
	if err := tw.Flush(); err != nil {
		return err
	}
	if status.Diagnostic != "" {
		_, err := fmt.Fprintf(out, "Diagnostic: %s\n", status.Diagnostic)
		return err
	}
	return nil
}

func init() {
	vmServicesCmd.AddCommand(vmServicesStatusCmd, vmServicesStartCmd, vmServicesStopCmd, vmServicesRestartCmd)
	vmCmd.AddCommand(vmServicesCmd)
}
