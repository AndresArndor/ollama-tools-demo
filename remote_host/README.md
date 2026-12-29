# Remote Agent setup

Use a separate disposable Linux VM or lab computer with no sensitive data. These instructions
target Ubuntu with systemd, OpenSSH, Python 3.10+, rootless Podman and cgroup v2.
The administrator performs the one-time installation. The service runs as `ollamaagent`,
without sudo, a login password or a general-purpose SSH shell. Never install the runner
on the Ollama laptop.

## 1. Create a dedicated key on the laptop

Run the following as the user that runs the web service. Use a new strong passphrase
when prompted. Keep the private key and passphrase out of chats, the repo, environment
variables and command arguments. Do not overwrite an existing key.

```bash
umask 077
install -d -m 700 ~/.config/ollama-chat
cd ~/.config/ollama-chat
ssh-keygen -t ed25519 -f remote -C ollama-remote
```

Copy only `remote.pub` and the three files `install.sh`, `storage.sh`, `runner.py`
to an administrator-controlled directory on the remote computer. Verify the public key
fingerprint there against `ssh-keygen -lf ~/.config/ollama-chat/remote.pub` on the laptop.

## 2. Provision the remote host

Start with a fresh VM and keep an administrator console open. Review the scripts first.
Take a VM snapshot and back up the SSH configuration and fstab before setup.
On the remote machine install the prerequisites.

```bash
sudo apt install openssh-server podman uidmap dbus-user-session fuse-overlayfs python3 e2fsprogs
```

Provide separate empty root-owned mounts at `/srv/ollama-agent/work` and
`/srv/ollama-agent/backups` with hard capacity limits of at most 5 GiB and 32 GiB
respectively. Give the backup volume enough room for six full copies, including staging.
Use `nodev,nosuid`. Alternatively the following **optional** command creates two new
ext4 loop images, reserves 37 GiB on /srv and adds two mounts to /etc/fstab.
It needs 42 GiB available and refuses an existing /srv/ollama-agent directory.

```bash
sudo bash storage.sh --allocate-37-gib
```

In the administrator-controlled directory run the installer once.

```bash
sudo bash install.sh "$PWD/remote.pub"
```

The installer creates the account and enables its systemd user manager. It pulls the
official Python slim image under that account, pins its local image ID, runs an
isolation probe and a file write, Python execution and deletion smoke test. This
creates an initial empty workspace snapshot. The installer then appends a user-specific Match block at the **end** of
/etc/ssh/sshd_config and installs a restricted public key. Check the effective settings
before reloading SSH. Do not place global directives beneath the Match block.
If any step fails, inspect the partial installation before continuing. Revert the
VM snapshot for a clean retry. No automatic rollback or SSH restart is performed.

```bash
sudo sshd -t
sudo sshd -T -C user=ollamaagent,host=localhost,addr=127.0.0.1 | grep -E '^(forcecommand|disableforwarding|authorizedkeysfile|authenticationmethods|permittty) '
sudo systemctl reload ssh.service
ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
cat /etc/ssh/ssh_host_ed25519_key.pub
```

Verify the forced Python runner, disabled forwarding and TTY, public-key-only auth and
/etc/ssh/ollama-agent.pub. Check that the host has no alternate SSH configuration,
trusted user CA, external key provider or privileged group membership granting extra
access to this account. Restrict incoming SSH to the laptop where feasible. A separate
VM firewall denying outbound connections adds protection if container isolation fails.
See [OpenSSH server controls](https://man.openbsd.org/sshd_config.5) and
[authorized key restrictions](https://man.openbsd.org/sshd.8).

## 3. Pin the host and unlock the key on the laptop

From the trusted remote console copy the host's **public** Ed25519 key. Use the actual
numeric address of the other machine in both files. The example uses a documentation IP.
For nonstandard ports use `[address]:port` in known_hosts. Compare the displayed
fingerprint to the one obtained on the console. Do not trust a blind key scan.

```bash
cd ~/.config/ollama-chat
umask 077
printf '%s\n' '{"alias":"linux-lab","address":"192.0.2.10","port":22,"user":"ollamaagent"}' > remote.json
printf '%s\n' '192.0.2.10 ssh-ed25519 REPLACE_WITH_VERIFIED_PUBLIC_KEY_DATA' > known_hosts
chmod 600 remote remote.pub remote.json known_hosts
ssh-keygen -lf known_hosts
```

The app reads only the profile, public identity and dedicated known_hosts file.
One profile is supported. It never prompts for passwords or accepts SSH options from the model.
Start a dedicated agent once per login. Leave it separate from your desktop SSH agent.
If one is already running on this socket, skip the first command.

```bash
ssh-agent -a "/run/user/$(id -u)/ollama-remote.sock" -s
SSH_AUTH_SOCK="/run/user/$(id -u)/ollama-remote.sock" ssh-add -t 1h ~/.config/ollama-chat/remote
```

Repeat the second command locally to unlock for another hour. Expiry affects new SSH
connections. Existing sessions retain access until they close. Other processes with
your local UID may also use this socket while unlocked. The server restricts that
key to the runner. See [ssh-add lifetimes](https://man.openbsd.org/ssh-add.1) and
[SSH identity and host-key checks](https://man.openbsd.org/ssh_config.5).

## 4. Enable and verify

Use the app's existing protected EnvironmentFile with a strong `OLLAMA_WEB_TOKEN`
and add `OLLAMA_REMOTE_AGENT=1`. Use a local Ollama installation and a trusted,
local tool-capable model. The sandbox's network restriction covers workloads only.
The app's configured model endpoint still receives model inputs and tool results.
Bind the web server to loopback. Do not proxy remote clients through a local proxy
that makes them appear to be localhost. A local client with the web token can submit
approved tasks directly. The browser confirmation protects against accidental sends.

Before restarting the web app, verify that chats, Telegram and benchmarks are idle
as described in [AGENTS.md](../AGENTS.md). Open the authenticated UI via
`http://127.0.0.1:8080` and select **Generation settings → Remote Agent**.
If missing, verify the feature flag, authentication, ownership and permissions of
the profile directory and files. Select **Test connection**. The SSH session runs a
probe checking cgroup CPU, memory, swap and PID limits, capabilities, seccomp,
read-only root, network interfaces and the workspace. Fix failing host configuration
instead of relaxing these checks.

For a smoke test, use a disposable workspace and ask the agent to create a small
Python script, run it, inspect its exit status and delete it. Run a second task that
prints a line and sleeps. Refresh during execution and use **Stop Agent**. Verify
on the host that no job remains. Test the connection again to list snapshots,
choose the desired time and confirm **Restore**. Restore replaces all current files,
including unrelated changes. It does not take another snapshot. If interrupted,
restore the same retained copy again before continuing.

## Execution and recovery

- Each command uses a new non-root, offline container with a read-only image, no
  capabilities or privilege escalation, private temporary storage and a single
  persistent writable workspace. Use relative paths. Shell state, background jobs
  and installed system packages do not survive a step. Prepare other runtimes
  offline in an administrator-controlled image if needed. Never mount credentials,
  laptop directories, container sockets or personal files. Containers share the
  host kernel and cannot guarantee complete isolation.
- One task at a time holds a host-side lock. Limits are two CPUs, 2 GiB RAM,
  no swap, 128 processes, 5 minutes per command and 30 minutes per task.
  The default is 12 model actions including status polls. A lower explicit tool
  iteration setting is respected. The browser receives at most 64 KiB of combined
  output per command. The model gets bounded excerpts. A zero final exit code
  cannot establish that the model fulfilled the goal.
- Snapshots are copies outside the sandbox. The newest five are shared across
  all chats using this host. Failed or cancelled tasks can change files. An
  unreadable file, a full volume or a copy timeout can block future tasks.
  Restore a known-good snapshot or have the remote administrator inspect the
  volumes. Keep independent backups of anything important.
- SSH disconnects and interrupted runs are never retried automatically. If the
  outcome is unconfirmed, inspect the host before approving another task. The
  runner stops jobs on EOF and Podman enforces an independent lifetime.
  See [Podman runtime controls](https://docs.podman.io/en/latest/markdown/podman-run.1.html).
- To revoke access, use Stop Agent, remove the key from the dedicated agent with
  `SSH_AUTH_SOCK="/run/user/$(id -u)/ollama-remote.sock" ssh-add -d ~/.config/ollama-chat/remote.pub`,
  and have the remote administrator move /etc/ssh/ollama-agent.pub out of place.
  Key removal alone does not stop active work. For emergency shutdown, power off
  the dedicated VM from its console. Clear the feature flag at the next idle
  restart. No password fallback, automatic host enrollment or local shell exists.
