---
name: desktop-display-fix
description: Fix the desktop box the-claw-den when its monitor is black after GRUB, the desktop is slow or low-FPS after a reboot, nvidia-smi cannot talk to the driver, or the box is off the network after a hardware change. Use for "the desktop screen is black", "the desktop is laggy after a reboot", "nvidia driver is broken on the box", "check the box is safe to reboot", "the box dropped off Wi-Fi".
---

# The desktop's display after a reboot

The box is Ubuntu 24.04 with an RTX 5070, Secure Boot on, and Canonical's **prebuilt, signed**
`linux-modules-nvidia-595-open-*` packages (no dkms). The monitor is on the NVIDIA card, so a kernel
with no NVIDIA module has nothing to draw the desktop with.

**The cause, 2026-12-04:** unattended-upgrades installed kernel `7.0.0-44` but logged the NVIDIA module
and driver packages as "kept back" every day from 11-23. The first reboot onto that kernel (for a new
SSD) gave a black screen after GRUB; `nvidia-smi` said it could not communicate with the driver. The
user's older "low FPS on some boots, fixed by toggling NVIDIA drivers" is probably the same mismatch
(not confirmed).

## 1. Check: does the newest kernel have a module?

```
ssh the-claw-den 'uname -r; ls /boot/vmlinuz-* | sort -V | tail -1;
  dpkg -l | grep -E "^ii +linux-modules-nvidia"; nvidia-smi --query-gpu=driver_version --format=csv,noheader'
```

Broken, or about to break at the next reboot: the newest `/boot/vmlinuz-<ver>` has no
`linux-modules-nvidia-595-open-<ver>` row. Run this check **before any planned reboot of the box**.

## 2. Fix: install the module for that kernel, then reboot

Both need the user's go-ahead: the install changes system packages and the reboot kills whatever wave
is running (`git fetch origin ops-status && git show origin/ops-status:status.json` first).

```
ssh the-claw-den 'apt-get -s install linux-modules-nvidia-595-open-generic-hwe-24.04 nvidia-driver-595-open | grep -vE "^(Inst|Conf) "'
ssh the-claw-den 'sudo -n DEBIAN_FRONTEND=noninteractive apt-get install -y linux-modules-nvidia-595-open-generic-hwe-24.04 nvidia-driver-595-open'
ssh the-claw-den 'modinfo nvidia | grep -E "^(version|signer)"'    # signer must be Canonical
ssh the-claw-den 'sudo -n systemctl reboot'
```

- **Name both packages.** The module for a new kernel pins a newer userspace driver (the `-44` module
  needed 595.112 over 595.91), so the meta alone is held back again.
- **It removes the older kernels' module packages**, so those kernels stop being a GRUB fallback. Say so.
- **Read the dry run first**: it should upgrade the 595 set and add one module package, nothing else.
- If the driver series has moved off 595, take the name from `dpkg -l | grep nvidia-driver`.

After the reboot, in a separate ssh: `nvidia-smi` lists `Xorg` and `gnome-shell`, and `/proc/cmdline`
has no `nomodeset`.

## Laggy desktop with a healthy driver (2026-12-15)

Mouse skipping and menus trailing the pointer after ~7.5 h of uptime, with the module matched, 4K at
60 Hz, the box idle and no USB resets. So the mismatch above is **not** the only cause of a laggy
desktop. Cause not identified; a reboot cleared it. The one trace was six
`Failed to create offscreen effect framebuffer` lines from `gnome-shell` in
`journalctl --user -b`, absent from the three boots before.

Next time, before rebooting: have the user press Alt+F2, type `r`, Enter (restarts the shell on X11,
windows survive) and see if that alone fixes it; and time the mouse's evdev reports while the user
moves it, to separate a dropping radio link (Logi Bolt receiver) from late drawing.

## The GRUB menu draws at 1080p

`/etc/default/grub` has `GRUB_GFXMODE=1920x1080,1280x720,auto` and `GRUB_GFXPAYLOAD_LINUX=keep`
(2026-12-15; backup `/etc/default/grub.bak-20261215`). At the panel's native 4K the Ubuntu/Windows
chooser redrew so slowly that keys lagged and repeated. Still slow: `GRUB_TERMINAL=console`.

## When ssh does not reach the box

The user has a text console (GRUB, edit the entry, add `nomodeset`, log in as `claw`); work through
them. **The box is on Wi-Fi, not ethernet.** A new PCI device renumbers the bus and renames the card
(it became `wlp12s0` on 2026-12-04), and the saved profile `0_wang` was pinned to the old name:
`nmcli connection up` failed with "interface names of the device and the connection didn't match".
The profile is unpinned now; if it recurs:

```
sudo nmcli connection modify 0_wang connection.interface-name ""
sudo nmcli connection up 0_wang
```

Its address is 192.168.0.79. No booting without the fix: pick the previous kernel under GRUB's
"Advanced options", if it still has its module package.
