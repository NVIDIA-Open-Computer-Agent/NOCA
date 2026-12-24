// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/spf13/cobra"
	"golang.org/x/crypto/ssh"

	"github.com/NVIDIA/NOCA/internal/vm"
)

func newVMTrustCommand() *cobra.Command {
	command := &cobra.Command{
		Use:   "trust",
		Short: "Pin an SSH host public key obtained through a trusted channel",
		Args:  cobra.NoArgs,
		RunE:  runVMTrust,
	}
	command.Flags().String("host", "", "SSH host or IP address (use an unbracketed IPv6 address)")
	command.Flags().Int("port", defaultSSHPort, "SSH port")
	command.Flags().String("host-key-file", "", "File containing one trusted SSH host public key (not a private key)")
	_ = command.MarkFlagRequired("host")
	_ = command.MarkFlagRequired("host-key-file")
	return command
}

func runVMTrust(cmd *cobra.Command, _ []string) error {
	key, err := readSSHHostPublicKey(mustGetString(cmd, "host-key-file"))
	if err != nil {
		return err
	}
	host := strings.TrimSpace(mustGetString(cmd, "host"))
	port, _ := cmd.Flags().GetInt("port")
	if err := vm.TrustHostKey(host, port, key); err != nil {
		return fmt.Errorf("trust SSH host key: %w", err)
	}
	fingerprint := ssh.FingerprintSHA256(key)
	if wantJSON() {
		return writeJSON(cmd.OutOrStdout(), struct {
			Host        string `json:"host"`
			Port        int    `json:"port"`
			Fingerprint string `json:"host_key_fingerprint"`
		}{host, port, fingerprint})
	}
	_, err = fmt.Fprintf(cmd.OutOrStdout(), "Trusted SSH host key for %s:%d: %s\n", host, port, fingerprint)
	return err
}

func readSSHHostPublicKey(path string) (ssh.PublicKey, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("open SSH host public key: %w", err)
	}
	defer func() { _ = file.Close() }()
	data, err := io.ReadAll(io.LimitReader(file, (64<<10)+1))
	if err != nil {
		return nil, fmt.Errorf("read SSH host public key: %w", err)
	}
	if len(data) > 64<<10 {
		return nil, errors.New("SSH host public key file exceeds 64 KiB")
	}
	key, _, options, rest, err := ssh.ParseAuthorizedKey(data)
	if err != nil || len(options) != 0 || strings.TrimSpace(string(rest)) != "" {
		return nil, errors.New("SSH host public key file must contain exactly one public key without options")
	}
	if _, certificate := key.(*ssh.Certificate); certificate {
		return nil, errors.New("SSH host public key file must contain a raw public key, not a certificate")
	}
	return key, nil
}

func runVMTestWithSSHDetails(cmd *cobra.Command, record vm.Record, port int, validator vm.SSHValidator) error {
	details, err := validator.Inspect(cmd.Context(), record.Address, port, record.Username, record.Password)
	return renderVMTestWithSSHDetails(cmd, record, details, err)
}

func renderVMTestWithSSHDetails(cmd *cobra.Command, record vm.Record, details vm.SSHTransportDetails, err error) error {
	if wantJSON() {
		result := newVMTestJSON(err)
		if err == nil {
			result.SSH = &details
		}
		return writeJSON(cmd.OutOrStdout(), result)
	}
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(cmd.OutOrStdout(), "VM %s is reachable at %s\nHost key: %s (%s)\nKey exchange: %s\nClient -> server: %s, MAC: %s\nServer -> client: %s, MAC: %s\n",
		record.DisplayName, record.Address, details.HostKeyFingerprint, details.HostKey, details.KeyExchange,
		details.ClientToServer.Cipher, sshMACDescription(details.ClientToServer.MAC),
		details.ServerToClient.Cipher, sshMACDescription(details.ServerToClient.MAC))
	return err
}

func sshMACDescription(mac string) string {
	if mac == "" {
		return "implicit (AEAD)"
	}
	return mac
}
