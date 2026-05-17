# Ubuntu 24.04 setup for Hailo-10H (Pi 5)

`bootstrap.sh` only handles the Python 3.13 venv + `hailo_platform` binding.
The four steps below cover everything underneath that: PCIe, kernel driver,
user-space runtime. One-time, ~10 minutes.

## 1. Enable PCIe in firmware

Append to the `[all]` section of `/boot/firmware/config.txt`:

```ini
dtparam=pciex1
dtparam=pciex1_gen=3
```

Reboot, then verify the NPU is on the bus:

```bash
lspci | grep -i hailo
# 0000:01:00.0 Co-processor: Hailo Technologies Ltd. Device 45c4 (rev 01)
```

## 2. Add the Raspberry Pi apt archive

The Hailo-10H `.deb`s are only published in the Raspberry Pi archive.

```bash
sudo apt install -y curl gnupg dkms linux-headers-$(uname -r)

curl -fsSL https://archive.raspberrypi.com/debian/raspberrypi.gpg.key \
  | sudo gpg --dearmor -o /usr/share/keyrings/raspberrypi-archive-keyring.gpg

echo "deb [arch=arm64 signed-by=/usr/share/keyrings/raspberrypi-archive-keyring.gpg] http://archive.raspberrypi.com/debian trixie main" \
  | sudo tee /etc/apt/sources.list.d/raspberrypi.list
```

Pin it so apt only pulls Hailo packages from there — create
`/etc/apt/preferences.d/raspberrypi-pin`:

```text
Package: *
Pin: origin archive.raspberrypi.com
Pin-Priority: 1

Package: h10-hailort-pcie-driver h10-hailort hailo* python3-h10-hailort
Pin: origin archive.raspberrypi.com
Pin-Priority: 1001
```

Then `sudo apt update`.

## 3. Install kernel driver + user-space runtime

```bash
sudo apt install -y h10-hailort-pcie-driver h10-hailort
sudo reboot
```

After reboot:

```bash
ls -l /dev/hailo0
hailortcli fw-control identify
# Device Architecture: HAILO10H
```

## 4. Bootstrap the venv

```bash
cd src/hailo_ipc
./bootstrap.sh
```

This downloads `python3-h10-hailort_5.1.1-1` via apt and extracts the `.deb`
manually — the package's `python3 >= 3.13` dependency is unsatisfiable on
Noble (system Python is 3.12), so plain `apt install` won't work. The binding
plus `hailo_ipc` end up in a fresh `.venv/` created by `uv venv --python 3.13`.

---

**Don't install `python3-h10-hailort` via `apt`** even if you've added the
archive: it will try to upgrade system Python and break the rest of Ubuntu.
`bootstrap.sh` extracts it into the venv instead. Same goes for the
`hailo-h10-all` metapackage — it pulls in TAPPAS and `python3-h10-hailort` as
hard deps and is similarly unsatisfiable on Noble.
