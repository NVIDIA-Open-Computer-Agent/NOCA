// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

package cmd

import (
	"bytes"
	"crypto/ed25519"
	"crypto/rand"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/NVIDIA/NOCA/internal/config"
	"github.com/NVIDIA/NOCA/internal/vm"
	"github.com/spf13/cobra"
	"golang.org/x/crypto/ssh"
)

func testHostPublicKey(t *testing.T) []byte {
	t.Helper()
	_, privateKey, err := ed25519.GenerateKey(rand.Reader)
	if err != nil {
		t.Fatal(err)
	}
	signer, err := ssh.NewSignerFromKey(privateKey)
	if err != nil {
		t.Fatal(err)
	}
	return ssh.MarshalAuthorizedKey(signer.PublicKey())
}

func TestVMTrustPinsOnePublicKeyAndRejectsReplacement(t *testing.T) {
	t.Setenv("HOME", t.TempDir())
	oldOutput := output
	output = "json"
	t.Cleanup(func() { output = oldOutput })
	keyPath := filepath.Join(t.TempDir(), "host.pub")
	key := testHostPublicKey(t)
	if err := os.WriteFile(keyPath, key, 0o600); err != nil {
		t.Fatal(err)
	}
	for range 2 {
		command := newVMTrustCommand()
		var output bytes.Buffer
		command.SetOut(&output)
		command.SetArgs([]string{"--host", "vm.example", "--port", "2222", "--host-key-file", keyPath})
		if err := command.Execute(); err != nil {
			t.Fatal(err)
		}
		var result map[string]any
		if err := json.Unmarshal(output.Bytes(), &result); err != nil {
			t.Fatal(err)
		}
		if result["host"] != "vm.example" || result["port"] != float64(2222) || !strings.HasPrefix(result["host_key_fingerprint"].(string), "SHA256:") {
			t.Fatalf("unexpected trust result: %v", result)
		}
	}
	contents, err := os.ReadFile(config.KnownHostsPath())
	if err != nil {
		t.Fatal(err)
	}
	if strings.Count(string(contents), "\n") != 1 || !strings.HasPrefix(string(contents), "[vm.example]:2222 ") {
		t.Fatalf("pin was not idempotent or used the wrong address: %s", contents)
	}
	assertVMTrustRejectsReplacement(t, keyPath)
}

func assertVMTrustRejectsReplacement(t *testing.T, keyPath string) {
	t.Helper()
	if err := os.WriteFile(keyPath, testHostPublicKey(t), 0o600); err != nil {
		t.Fatal(err)
	}
	command := newVMTrustCommand()
	command.SetOut(&bytes.Buffer{})
	command.SetErr(&bytes.Buffer{})
	command.SetArgs([]string{"--host", "vm.example", "--port", "2222", "--host-key-file", keyPath})
	if err := command.Execute(); err == nil || !strings.Contains(err.Error(), "key mismatch") {
		t.Fatalf("replacing a trusted key returned %v", err)
	}
}

func TestReadSSHHostPublicKeyRejectsAmbiguousFiles(t *testing.T) {
	key := string(testHostPublicKey(t))
	for name, contents := range map[string]string{
		"empty": "", "invalid": "not a key", "multiple": key + key,
		"options": "command=\"whoami\" " + key, "oversized": strings.Repeat("x", 65537),
	} {
		t.Run(name, func(t *testing.T) {
			path := filepath.Join(t.TempDir(), "host.pub")
			if err := os.WriteFile(path, []byte(contents), 0o600); err != nil {
				t.Fatal(err)
			}
			if _, err := readSSHHostPublicKey(path); err == nil {
				t.Fatal("accepted invalid public key file")
			}
		})
	}
}

func TestVMSSHDetailsRendering(t *testing.T) {
	oldOutput := output
	t.Cleanup(func() { output = oldOutput })
	record := vm.Record{DisplayName: "vm-test", Address: "192.0.2.10", Password: "private-password", ServiceAuthToken: "private-token"}
	details := vm.SSHTransportDetails{
		KeyExchange: "curve25519-sha256", HostKey: ssh.KeyAlgoED25519, HostKeyFingerprint: "SHA256:test",
		ClientToServer: vm.SSHDirectionDetails{Cipher: "aes256-gcm@openssh.com"},
		ServerToClient: vm.SSHDirectionDetails{Cipher: "aes128-ctr", MAC: "hmac-sha2-256-etm@openssh.com"},
	}
	for _, format := range []string{"text", "json"} {
		t.Run(format, func(t *testing.T) {
			output = format
			command := newVMTrustCommand()
			var result bytes.Buffer
			command.SetOut(&result)
			if err := renderVMTestWithSSHDetails(command, record, details, nil); err != nil {
				t.Fatal(err)
			}
			for _, want := range []string{details.KeyExchange, details.HostKey, details.HostKeyFingerprint, details.ClientToServer.Cipher, details.ServerToClient.Cipher, details.ServerToClient.MAC} {
				if !strings.Contains(result.String(), want) {
					t.Errorf("output missing %q: %s", want, &result)
				}
			}
			if strings.Contains(result.String(), record.Password) || strings.Contains(result.String(), record.ServiceAuthToken) {
				t.Fatal("SSH diagnostics exposed credentials")
			}
			assertSSHDetailsFailureOutput(t, command, &result)
		})
	}
}

func assertSSHDetailsFailureOutput(t *testing.T, command *cobra.Command, result *bytes.Buffer) {
	t.Helper()
	result.Reset()
	failure := errors.New("host key mismatch")
	err := renderVMTestWithSSHDetails(command, vm.Record{}, vm.SSHTransportDetails{}, failure)
	if !wantJSON() {
		if !errors.Is(err, failure) || result.Len() != 0 {
			t.Fatalf("text failure = %v, %s", err, result)
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	var status vmTestJSON
	if err := json.Unmarshal(result.Bytes(), &status); err != nil {
		t.Fatal(err)
	}
	if status.OK || status.Error != failure.Error() || status.SSH != nil {
		t.Fatalf("JSON failure contains incorrect status or SSH details: %#v", status)
	}
}
