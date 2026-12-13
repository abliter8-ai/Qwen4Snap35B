# IP-549 step 0: preparation for the firmware memory governor (memlat) on a Snap

Date: 2026-12-09. Scope: research only. No host was changed. Host reads were made on snap3.
Each answer names its source: a URL, or a command that was run on snap3 or on max.
"Not found" means that no source was found. "Not run" means that the command is proposed and was not executed.

## Summary

- The driver has no table for the 8-core chip. It gives Purwa the 12-core (hamoa) table. See section 3.
- The eight driver patches apply to the source of our kernel (`7.2.2-jg-1`) with no change. They were not compiled here.
- The host has all build tools for a plain kernel build. No package install is necessary.
- GRUB on the host can start an entry for one boot only. The next boot uses the present entry again.
- The series is refused upstream (NACK, 2026-09-08). Qualcomm keeps an older version in its own product kernel branch, whose device tree gives Purwa boards the node.
- No fix exists for the two known faults (timers not stopped at shutdown, reset under GPU load on one laptop).

## 1. Kernel source for `7.2.2-jg-1-qcom-x1e`

**Repository and tag.** `https://github.com/jglathe/linux_ms_dev_kit`, tag `jg/ubuntu-qcom-x1e-7.2.2-jg-1`, commit `87bcf07d1ed79960c0f2e769ada5b8b05fd35c48`.

- The running kernel says who built it: `Linux version 7.2.2-jg-1-qcom-x1e (jglathe@angrybox) (aarch64-linux-gnu-gcc-15 (Ubuntu 15.2.0-16ubuntu1) 15.2.0 ...) #1 SMP PREEMPT_DYNAMIC Wed Sep 2 14:46:59 CEST 2026` (`cat /proc/version`).
- The package changelog on the host has `linux-qcom-x1e (7.2.2-jg-1) resolute`, signed "Jens Glathe, Wed, 02 Sep 2026". Its last line is "drm/msm/dp: Mark the link bad when an active sink is replugged". The tag commit has the same subject (`gh api repos/jglathe/linux_ms_dev_kit/commits/<tag>`).
- The tag `Makefile` has VERSION 7, PATCHLEVEL 2, SUBLEVEL 2.
- The branch `jg/ubuntu-qcom-x1e-7.2.y` was rebased after the tag (compare: "diverged"). Use the tag, not the branch.
- The package is not from the Ubuntu archive. `apt-cache policy linux-image-7.2.2-jg-1-qcom-x1e` shows only `/var/lib/dpkg/status`. The packages come from the developer's Google Drive folders (wiki page "Installing with the new-ish Resolute (26.04) Ubuntu extended image" in the same repository; CR-296).
- `hwe-qcom-x1e-meta 33` and `ubuntu-x1e-settings 33` are from the Ubuntu archive (`resolute/main`). They hold settings only (a GRUB defaults file, dracut and initramfs settings). They do not hold the kernel (`dpkg -L`).

**How the Debian packages are built.** The tree has the Ubuntu kernel packaging: `debian/`, `debian.qcom-x1e/`, and `debian/debian.env` with `DEBIAN=debian.qcom-x1e`. The script `rebuild.sh` at the top of the tree does this:

```
fakeroot debian/rules clean        # only when debian/changelog differs from debian.qcom-x1e/changelog
dh_clean
dpkg-buildpackage -d -b -k'<the developer's key>'     # on arm64; -aarm64 is added for a cross build
```

`debian.qcom-x1e/rules.d/arm64.mk` sets `flavours = qcom-x1e`, `build_image = vmlinuz.efi`, `do_dtbs = true`, `do_zfs = true`, the perf and bpf tools, and `do_stubble = false`.
This path needs many build packages (debhelper, fakeroot, the tools' libraries, zfs sources). The host does not have debhelper or fakeroot (`dpkg -l`). Do not use this path for step 0. Section 6 uses a plain kernel build.

**Where the config comes from.** `debian.qcom-x1e/config/annotations` in the tree (header: `FORMAT: 4`, `FLAVOUR: arm64-qcom-x1e`). The result for our kernel is on the host: `/boot/config-7.2.2-jg-1-qcom-x1e` (371,851 bytes). Section 6 starts from that file.

**One discrepancy.** The tag has `do_stubble = false` (commit `116526523ce5`, 2026-09-01, "Ubuntu: change default generation to nostubble"). The installed `/boot/vmlinuz-7.2.2-jg-1-qcom-x1e` is nevertheless a stubble image: its PE header has 48 sections, of which 39 are `.dtbauto`, plus `.hwids` and `.linux` (read with a Python PE parser on the host). The developer built the installed image with stubble switched on. The source of that switch was not found.

## 2. The memlat patch set

**Source.** `https://github.com/omacom/omarchy-pkgs`, folder `pkgbuilds/linux-omarchy-aarch64/`, read at commit `55214f394697556f30f6429e6f7fabd5db8ea144` (2026-12-09). Raw URL base:
`https://raw.githubusercontent.com/omacom/omarchy-pkgs/55214f394697556f30f6429e6f7fabd5db8ea144/pkgbuilds/linux-omarchy-aarch64/`

| File | RFC v8 patch | Necessary for Purwa |
| --- | --- | --- |
| `2320-firmware-arm_scmi-Add-SCMI-QCOM-Generic-Extension-Pr.patch` | 01/10, protocol documentation | no (text only); apply it to keep the series whole |
| `2321-dt-bindings-firmware-arm-scmi-Add-Qualcomm-Generic-E.patch` | 02/10, device-tree binding | no (text only) |
| `2322-firmware-arm_scmi-vendors-Add-QCOM-SCMI-Generic-Exte.patch` | 03/10, vendor protocol 0x80 | yes |
| `2323-PM-devfreq-Add-new-target_freq-attribute-flag-for-go.patch` | 04/10, devfreq core | yes |
| `2324-PM-devfreq-Add-new-track_remote-flag-for-governors.patch` | 05/10, devfreq core | yes |
| `2325-PM-devfreq-Add-a-governor-for-tracking-remote-device.patch` | 06/10, "remote" governor | yes |
| `2326-PM-devfreq-Introduce-the-QCOM-SCMI-Memlat-devfreq-dr.patch` | 07/10, the memlat driver | yes |
| `2327-arm64-dts-qcom-glymur-Enable-LLCC-DDR-DDR_QOS-DVFS.patch` | 08/10, Glymur device tree | no (another chip) |
| `2997-PM-devfreq-qcom-scmi-memlat-disable-polling-by-defau.patch` | not in the RFC; omarchy's own, 2026-11-26 | yes (stops 2 ms polling of the mailbox) |

- RFC patches 09/10 (hamoa device tree, adds `protocol@80`) and 10/10 (Kaanapali) are not in omarchy-pkgs. This agrees with the omarchy issue: the driver is shipped and the node is not.
- The SHA-256 values of the files as downloaded on 2026-12-09 are in section 6, step 1.

**Kernel version of the patches.** `PKGBUILD` has `pkgver=7.3.6`, `pkgrel=51`. `config.aarch64` has the header "Linux/arm64 7.3.0".

**RFC v8 on lore.** Cover letter (2026-07-24, "[PATCH RFC 00/10] firmware: arm_scmi: vendors: Qualcomm Generic Vendor Extensions"):
`https://lore.kernel.org/all/20260724-rfc_v8_scmi_memlat-v1-0-cb732bcff1f4@oss.qualcomm.com/`
Patch N of 10: `https://lore.kernel.org/r/20260724-rfc_v8_scmi_memlat-v1-N-cb732bcff1f4@oss.qualcomm.com` with N = 1 to 10. Each omarchy file has its `Link:` line with this address.
The subject has no "v8". The message id and the change list ("Changes in v8") give the version.
No newer version was found (lore search for "memlat" from 2026-09-01: the newest messages are replies to this thread).

**Kconfig options that the patches add.**

- `QCOM_SCMI_GENERIC_EXT` (tristate, depends on `ARM_SCMI_PROTOCOL`): the vendor protocol. Module `qcom-generic-ext`.
- `DEVFREQ_GOV_REMOTE` (tristate): the "remote" governor. Module `governor_remote`.
- `SCMI_QCOM_MEMLAT_DEVFREQ` (tristate, depends on `QCOM_SCMI_GENERIC_EXT`, selects `DEVFREQ_GOV_REMOTE`): the driver. Module `scmi-qcom-memlat-devfreq`.
- omarchy sets all three to `y`. Qualcomm's product kernel sets them to `y`, `y`, `m` (`arch/arm64/configs/qcom.config` on branch `qcom-6.18.y`).

**Does the set depend on something that 7.2 does not have?** No dependency was found. Three checks:

1. The files that the nine patches touch were downloaded from the tag. `git apply` applied all nine in sequence with exit code 0. Only `MAINTAINERS` (2 hunks) and `glymur.dtsi` (3 hunks) had line offsets. Run on max, in `scratchpad/applytree3`.
2. The interfaces that the new code calls exist at the tag: `of_machine_get_match_data()` (`include/linux/of.h` line 414), the faux device interface (`include/linux/device/faux.h`), the public header `include/linux/devfreq-governor.h`, and `version` and `xops` in `struct scmi_protocol_handle` (`drivers/firmware/arm_scmi/protocols.h`). Qualcomm had to backport these to 6.18 (`https://github.com/qualcomm-linux/kernel/pull/1433`); 7.2 has them.
3. A user tested patches 1 to 9 "on top of 7.2.8" on a Surface Pro 11 (`https://lore.kernel.org/all/20261018155425.1299660-1-ramonjesusmiranda@gmail.com/`).

The set was **not compiled** against the tag in this task.

## 3. Purwa support

**Where the per-chip data is.** In the driver, not in the device tree. `drivers/devfreq/scmi-qcom-memlat-devfreq.c` (patch 2326) has fixed tables. It selects one with `of_machine_get_match_data()` on the root `compatible` of the device tree:

```
{ .compatible = "qcom,glymur",    .data = &glymur_memlat_data },
{ .compatible = "qcom,mahua",     .data = &glymur_memlat_data },
{ .compatible = "qcom,x1e80100",  .data = &hamoa_memlat_data },
{ .compatible = "qcom,x1p42100",  .data = &hamoa_memlat_data },
{ .compatible = "qcom,kaanapali", .data = &kaanapali_memlat_data },
```

The device tree gives only the switch: the node `protocol@80 { reg = <0x80>; }` below `/firmware/scmi`.

**Is there data for Purwa?** No separate data. `qcom,x1p42100` uses `hamoa_memlat_data`, the 12-core table. The strings `purwa` and `x1-26-100` are not in the driver. Qualcomm's own branch `qcom-6.18.y` (older RFC v6 of the driver, `scmi-qcom-memlat-cfg.h`) has the same mapping and the same masks.

**Which table this host gets.** The root `compatible` on the host is `lenovo,purwa-ideacentre-mini-01q8x10`, `lenovo,thinkpad-t14s`, `qcom,x1e80100` (`/proc/device-tree/compatible`; the same in the tag's `purwa-lenovo-ideacentre-mini-01q8x10.dts`). It has no `qcom,x1p42100`. The match is `qcom,x1e80100`. The result is the same table.

**What depends on the cluster layout.**

- The host has 8 CPUs in two clusters of four: `cpu@0`–`cpu@300` and `cpu@10000`–`cpu@10300`, `cpu-map` with `cluster0` and `cluster1` (`/proc/device-tree/cpus`). `purwa.dtsi` deletes `cpu8`–`cpu11`, `cpu_map_cluster2` and `cluster_pd2` from `hamoa.dtsi`.
- The hamoa table has fixed monitor masks for three clusters of four:
  - `ddr`: `mon_0` 0xf, `mon_1` 0xf0, `mon_2` 0xf00, `mon_3` 0xfff (the compute monitor).
  - `llcc`: `mon_0` 0xf, `mon_1` 0xf0, `mon_2` 0xf00.
  - `ddr-qos`: `mon_0` 0xf, `mon_1` 0xf0, `mon_2` 0xf00.
- On the 8-core chip, `mon_2` of each bus names CPUs 8 to 11, which do not exist, and `mon_3` names 12 CPUs.
- The only value that the driver reads from the system is the group mask: `SET_MEM_GROUP` sends `cpu_possible_mask`, which is 0xff here.
- The protocol text in patch 2320 says that the monitor mask "must be a subset of the group's cpumask". On this chip 0xf00 and 0xfff are not subsets of 0xff. If the firmware applies this rule, `SET_MONITOR` fails for `mon_2`, the probe stops with "failed to configure monitor mon_2", and memlat does not start. If the firmware does not apply the rule, the two usable monitors per bus cover all 8 CPUs.
- Qualcomm's older driver (branch `qcom-6.18.y`) sends group mask 0, not the possible-CPU mask (`msg.cpumask = 0`). So the subset rule cannot fail there in the same way. v8 is different in this point.
- On that branch `purwa.dtsi` includes `hamoa.dtsi`, which has `protocol@80`; `purwa-iot-evk.dts` has `qcom,x1p42100`; `qcom.config` builds the driver as a module. `purwa-iot-evk` is one of the CI boards of the branch (test matrix in `https://github.com/qualcomm-linux/kernel/pull/1081`). A test result that shows memlat running on that board was not found. Qualcomm also says that the module does not load by itself (section 5).
- Qualcomm (Sibi Sankar, 2026-08-20) wrote about v8: "The current version works as is on Hamoa/Purwa/Glymur/Mahua/Kaanapali" (quoted in `https://lore.kernel.org/all/20260908-optimal-alpaca-of-justice-f55bba@sudeepholla/`).
- No public test of memlat on an X1-26-100 or an X1P-42-100 machine was found (GitHub issue search: "memlat purwa", "memlat x1p42100", "memlat X1-26-100").

**CPU frequency maps.** They are fixed in the same table, in MHz. Rows for `ddr`: 999→547, 1440→768, 1671→1555, 2189→2092, 2516→3187, 3860→4224. Rows for `llcc`: 999→300, 1440→466, 1671→600, 2189→806, 2516→933, 3860→1066. Rows for `ddr-qos`: 2189→0, 3860→1.

- The X1-26-100 has a maximum of 2.976 GHz (`https://www.qualcomm.com/laptops/products/snapdragon-x-elite`, product table). The table was written for a chip with 3.4 GHz and a 4.0 GHz boost.
- The top rows (DDR 4224 MHz, LLCC 1066 MHz, QoS level 1) are reached only when the firmware uses the first row at or above the CPU frequency, and the CPU is above 2516 MHz (above 2189 MHz for QoS). A report on a 12-core laptop shows LLCC at 1066 MHz with 12 threads (omarchy issue 18254, comment of 2026-12-02), which agrees with that reading. The rule itself is in the firmware: not found in the documentation.
- A Snap that holds its CPUs at or below 2516 MHz gets at most DDR 3187 MHz and LLCC 933 MHz from this table.

**Device tree part.** `/firmware/scmi` comes from `hamoa.dtsi` and `purwa.dtsi` does not change it. The node on the host has `compatible = "arm,scmi"`, two mailboxes, `shmem`, and one child `protocol@13`. The one new child node is the whole device-tree change. RFC patch 09/10 adds it to `hamoa.dtsi` and its text says "on Hamoa/Purwa SoCs".

## 4. Device tree and boot chain on this host

**Which DTB.** `purwa-lenovo-ideacentre-mini-01q8x10.dtb`, not the `hamoa-…` file.

- `/proc/device-tree/model` is "Lenovo IdeaCentre Mini 01Q8X10 (Purwa)".
- GRUB loads `/boot/snap-purwa/7.2.2-jg-1-qcom-x1e/purwa-lenovo-ideacentre-mini-01q8x10.dtb`. Its SHA-256 is `71c26e5830df85be63ab5eb84090916e1f99463eb71cd184d8fb57f26e481b2f`, the same as `/usr/lib/firmware/7.2.2-jg-1-qcom-x1e/device-tree/qcom/purwa-lenovo-ideacentre-mini-01q8x10.dtb` (`sha256sum`).

**Boot chain.**

1. Firmware entry `Boot0005 "ubuntu"` → `\EFI\ubuntu\shimaa64.efi` (`efibootmgr`: `BootCurrent 0005`, `BootOrder 0005,0001,0002`; 0001 and 0002 are PXE).
2. shim → `grubaa64.efi`. `/boot/efi/EFI/ubuntu/grub.cfg` finds the root file system and loads `/boot/grub/grub.cfg`.
3. GRUB 2.14 (`grub-efi-arm64 2.14-2ubuntu1`). systemd-boot is not in use: `bootctl` is not installed.
4. The default entry is the id `snap-purwa-7.2.2-jg-1`. `/etc/default/grub.d/99-snap-purwa.cfg` sets `GRUB_DEFAULT='snap-purwa-7.2.2-jg-1'` and `GRUB_SAVEDEFAULT=false`. `/boot/grub/grub.cfg` line 40 has `set default="snap-purwa-7.2.2-jg-1"`. `GRUB_TIMEOUT=0`, hidden.
5. The entry is written by `/etc/grub.d/41_snap_purwa` (IP-296). It has a `linux` line, an `initrd` line and a `devicetree` line. GRUB gives the DTB to the kernel as an EFI configuration table.
6. Secure Boot is off: the EFI variable `SecureBoot` has value 0. The kernel image is not signed (CR-296).

**What stubble is.** "A minimal UEFI kernel boot stub" from Ubuntu that loads a device tree that is built into the kernel image (`https://github.com/ubuntu/stubble`, README). It finds the machine by SMBIOS hardware ids, or it replaces a DTB that is already installed when the `compatible` strings match. `stubble.dtb_override=false` switches that replacement off (`pe.c`, `pe_use_this_dtb()`), so the DTB from GRUB stays. With the parameter at its default (`true`), a stubble image that has a built-in DTB with the same `compatible` replaces the DTB from GRUB, and a changed DTB is lost. The installed image has no `.machdb` section, so the model-name path does not replace it either.
A kernel from a plain build has no stubble. It uses the DTB from GRUB. The parameter then has no effect.

**Other facts.**

- The present initramfs was made by dracut 110 (`usr/lib/dracut/dracut-110-11ubuntu0.1` is in it). It holds the 11 board firmware files below `usr/lib/firmware/updates/qcom/x1p42100/LENOVO/91B6/`. `/etc/kernel/postinst.d/dracut` runs `dracut --force /boot/initrd.img-<version> <version>`.
- `/` is ext4 on a plain partition (`/dev/nvme0n1p2`), so GRUB can write `/boot/grub/grubenv`. The file is empty now (`grub-editenv list`).
- `flash-kernel` is installed. Its database has no entry for this machine. It is not part of the chain.

**A second entry, with the present entry as the default.** Add a second script, `/etc/grub.d/42_snap_purwa_memlat`, with a new id, and run `update-grub`. The default does not change, because it is an id in `99-snap-purwa.cfg` and not a position. Section 6 has the commands.

**One boot only.** `grub-reboot <id>` writes `next_entry=<id>` into `/boot/grub/grubenv`. The start of `grub.cfg` (lines 30 to 41, from `00_header`) does this on the next boot:

```
if [ "${next_entry}" ] ; then
   set default="${next_entry}"
   set next_entry=
   save_env next_entry
   set boot_once=true
else
   set default="snap-purwa-7.2.2-jg-1"
fi
```

GRUB erases `next_entry` before it starts the kernel. A reset, a hang with a power cycle, or a normal restart then starts `snap-purwa-7.2.2-jg-1`. The two custom entries do not call `recordfail` or `initrdfail`, so a failed boot adds no menu delay and no second try. Do not use `grub-set-default`: that change stays.

## 5. Faults and fixes

**Upstream status.**

- The SCMI maintainer refused the interface on 2026-09-08: "If it helps take this as NACK for the current interface" and "please re-design MEMLAT and any other algorithm as a separate vendor protocol" (`https://lore.kernel.org/all/20260908-optimal-alpaca-of-justice-f55bba@sudeepholla/`).
- Qualcomm, 2026-11-25, in its own kernel repository: "our scmi patches are NAKd and will be dropped in the next cycle. so we have no bandwidth for ^^" (`https://github.com/qualcomm-linux/kernel-topics/pull/2391`, comment by the pull request's author, GitHub user `ppapaniy`; the RFC is sent by Pragnesh Papaniya).
- Qualcomm put an older version of the series back on its product branch `qcom-6.18.y` on 2026-11-15 (`https://github.com/qualcomm-linux/kernel/pull/1433`; the review bot there names it RFC v6). It was reverted on 2026-09-11 for a build fault in an out-of-tree GPU module, not for a run-time fault (`https://github.com/qualcomm-linux/kernel/pull/1081`).
- The firmware interface is fixed in shipped firmware (Qualcomm in the same thread). A new upstream driver will have another kernel interface. Our patches stay local patches.

**Modules do not load by themselves.**

- The same pull request: "SCMI framework is currently broken and modules don't auto-load" (its description), and "the scmi framework works with both scmi memlat devfreq and scmi generic set to M or both set to Y" (a second commenter, GitHub user `QuinAsura`).
- A user on 7.2.8: "the protocol 0x80 module (qcom-generic-ext) does not get autoloaded from the protocol@80 node here, so I load it and scmi-qcom-memlat-devfreq from a service at boot" (lore, 2026-10-18, address in section 2).
- Section 6 uses this: both as modules, loaded by hand. The boot is then a control with memlat off, and `modprobe -r` stops memlat.

**Shutdown timer problem.** Not fixed anywhere.

- Report: `https://lkml.iu.edu/hypermail/linux/kernel/2611.1/09761.html` (2026-11-10). The driver sends `MEMLAT_STOP_TIMER` only from `.remove`, and the SCMI bus has no shutdown hook.
- The driver in omarchy-pkgs at `55214f39` and in `qcom-6.18.y` (head `8f01eb6284fd`, 2026-12-03) is the same in this point: `grep` for "shutdown" and "reboot" finds nothing.
- No reply from Qualcomm on the thread. The thread list has no message below the reports of 2026-11-04, 2026-11-11 and 2026-12-02.
- The protocol text says about the stop command: "Suspends the firmware sampling and voting loop ... The configured monitors and freq maps are retained" (patch 2320). What the bus levels do after the stop: not found.

**GPU bandwidth-vote timeout and reset (one Yoga Slim 7x).**

- The cause is not known. The reporter saw two faults in two runs of a browser benchmark with memlat on: a black screen after a warm restart into a kernel without the node (`HFI_H2F_MSG_GX_BW_PERF_VOTE ... timed out`), and one reset during the run. A cold boot was good.
- A different machine (Surface Laptop 7 15") ran 6 h 7 min of browser, GPU and memory load with memlat on and had no reset and no GPU fault (omarchy issue 18254, 2026-12-08). It did not test the warm restart into a kernel without the node.
- linux-omarchy has had a fix for an interrupt race in the GPU's GMU driver since 2026-11-23: `2294-drm-msm-a6xx-the-HFI-IRQ-clears-only-the-CM3-fault-b.patch`. It gave the same timeout text on another Adreno GPU (Adreno 740). It is not shown to be the cause on the Yoga. The Yoga was not tested again (issue comment of 2026-12-08).
- Our tag does not have that fix: `a6xx_hfi_irq()` at the tag clears all bits that it reads. The patch applies to the tag (`git apply --check`, exit code 0).
- The maintainer's position: the node stays out of the omarchy device trees until the Yoga faults are tested again (issue 18254, last comment).

**Mailbox polling.** The v8 driver polls each of the three devfreq devices every 2 ms. On a Yoga this gave 3,100 mailbox interrupts per second and +0.5 W at idle (`https://lore.kernel.org/all/auukrIsbbd3q-qh-@tour-anthony.aruhier.fr/`, 2026-11-04). Patch 2997 sets the polling to 0. Then `trans_stat` does not change; `cur_freq` still reads the firmware when it is read.

**New measurement that explains the gain.** On a 12-core laptop the DDR clock is already at its top step without memlat. With memlat `llcc` goes from 466 to 1066 MHz and `ddr-qos` from 1 to 100 under load (lore, 2026-12-02: `https://lore.kernel.org/all/20261202034358.38384-1-felipe.infante.de.castro@gmail.com/`). The gain comes from the cache controller clock and the DDR QoS level.

## 6. Proposed build and boot procedure

None of these commands was run. Run them on snap3 only, in its test window (lane out of the pool).
`sudo` is necessary where it is written. `V=7.2.2-jg1-memlat` is the new kernel release name.

Design, in three points:

- Same source, same config, same DTB as the present kernel. The only changes are the eight patches, three config options and one device-tree node.
- The driver is built as modules and is not loaded at boot. The first minutes of the boot are a control with memlat off.
- No Debian package. Seven paths and one copy of `grub.cfg` are added, and one `update-grub` is run. Removal is the reverse.

**Step 1. Get the source and the patches.**

```bash
mkdir -p ~/inference/ip549/kernel && cd ~/inference/ip549/kernel
git clone --depth 1 --branch jg/ubuntu-qcom-x1e-7.2.2-jg-1 https://github.com/jglathe/linux_ms_dev_kit.git src
git -C src rev-parse HEAD          # must be 87bcf07d1ed79960c0f2e769ada5b8b05fd35c48

mkdir -p patches && cd patches
B=https://raw.githubusercontent.com/omacom/omarchy-pkgs/55214f394697556f30f6429e6f7fabd5db8ea144/pkgbuilds/linux-omarchy-aarch64
for f in \
  2320-firmware-arm_scmi-Add-SCMI-QCOM-Generic-Extension-Pr.patch \
  2321-dt-bindings-firmware-arm-scmi-Add-Qualcomm-Generic-E.patch \
  2322-firmware-arm_scmi-vendors-Add-QCOM-SCMI-Generic-Exte.patch \
  2323-PM-devfreq-Add-new-target_freq-attribute-flag-for-go.patch \
  2324-PM-devfreq-Add-new-track_remote-flag-for-governors.patch \
  2325-PM-devfreq-Add-a-governor-for-tracking-remote-device.patch \
  2326-PM-devfreq-Introduce-the-QCOM-SCMI-Memlat-devfreq-dr.patch \
  2997-PM-devfreq-qcom-scmi-memlat-disable-polling-by-defau.patch
do curl -fsSLO "$B/$f"; done

cat > SHA256SUMS <<'EOF'
b4d9fa5b26b49a22531409ffb6cad3128fb9ab1ddd26a82897424187b1b76b8d  2320-firmware-arm_scmi-Add-SCMI-QCOM-Generic-Extension-Pr.patch
c59e76f01fd088674eddf5e500e3112f0eb2f44402b8bec158145a255fe379c4  2321-dt-bindings-firmware-arm-scmi-Add-Qualcomm-Generic-E.patch
c5f2370c2317c1ce91de6c223aa9099d5caf0de31fa3a505ee155f758101d55f  2322-firmware-arm_scmi-vendors-Add-QCOM-SCMI-Generic-Exte.patch
b096e884898b7bc22c2afc87b1f671a3a4e134f47cc8781f11d61c9fb42e7cde  2323-PM-devfreq-Add-new-target_freq-attribute-flag-for-go.patch
f209eafd3175a575fe3c13cc3c9ec83938338499fcd0a0e398bcfd7522780e54  2324-PM-devfreq-Add-new-track_remote-flag-for-governors.patch
c856d46e76691f6ca9f0666290c99e9581db85f01e37b672b0ba4bf5ba1a5849  2325-PM-devfreq-Add-a-governor-for-tracking-remote-device.patch
f8ac906016ddc8b2fb51315999382c3e648bff76191bc811d513e7e00d351038  2326-PM-devfreq-Introduce-the-QCOM-SCMI-Memlat-devfreq-dr.patch
69cb49766ed7606f5d2f498cf4399e46dae0144fd282d75c1d1f8db666357391  2997-PM-devfreq-qcom-scmi-memlat-disable-polling-by-defau.patch
EOF
sha256sum -c SHA256SUMS            # 8 x OK
cd ..
ok=1
for p in 2320 2321 2322 2323 2324 2325 2326 2997; do
  git -C src apply --verbose "$PWD"/patches/$p-*.patch || { ok=0; break; }
done
echo "applied=$ok"                 # applied=1: stop if it is 0
ls src/drivers/devfreq/scmi-qcom-memlat-devfreq.c src/drivers/devfreq/governor_remote.c \
   src/drivers/firmware/arm_scmi/vendors/qcom/qcom-generic-ext.c src/include/linux/scmi_qcom_protocol.h
grep -n "polling_ms = 0" src/drivers/devfreq/scmi-qcom-memlat-devfreq.c     # one line (patch 2997)
```

**Step 2. Config: the installed config plus three options.**

```bash
cd ~/inference/ip549/kernel && mkdir -p build
cp /boot/config-7.2.2-jg-1-qcom-x1e build/.config
make -C src O="$PWD/build" olddefconfig
src/scripts/config --file build/.config \
  -m QCOM_SCMI_GENERIC_EXT -e DEVFREQ_GOV_REMOTE -m SCMI_QCOM_MEMLAT_DEVFREQ \
  --set-str VERSION_SIGNATURE "Ubuntu 7.2.2-jg1-memlat 7.2.2"
make -C src O="$PWD/build" olddefconfig
grep -E "CONFIG_(QCOM_SCMI_GENERIC_EXT|DEVFREQ_GOV_REMOTE|SCMI_QCOM_MEMLAT_DEVFREQ)=" build/.config
#   CONFIG_QCOM_SCMI_GENERIC_EXT=m   CONFIG_DEVFREQ_GOV_REMOTE=y   CONFIG_SCMI_QCOM_MEMLAT_DEVFREQ=m
diff <(grep -v '^#' /boot/config-7.2.2-jg-1-qcom-x1e | sort) <(grep -v '^#' build/.config | sort)
#   only the three new options and VERSION_SIGNATURE: stop if there are more lines
```

The compiler on the host is the compiler of the installed config (`gcc-15 15.2.0-16ubuntu1`). `CONFIG_DEBUG_INFO_NONE=y`, so `pahole` is not necessary. The module signing key is made during the build (`CONFIG_MODULE_SIG_KEY="certs/signing_key.pem"`, `CONFIG_SYSTEM_TRUSTED_KEYS=""`).

**Step 3. Build.** The lane must be stopped first (`sudo systemctl stop snap-qwen4`), or use `-j4`.

```bash
cd ~/inference/ip549/kernel
nice -n 19 make -C src O="$PWD/build" LOCALVERSION=-jg1-memlat -j8 2>&1 | tee build.log
make -C src O="$PWD/build" LOCALVERSION=-jg1-memlat -s kernelrelease     # 7.2.2-jg1-memlat
ls -l build/arch/arm64/boot/vmlinuz.efi \
      build/drivers/devfreq/scmi-qcom-memlat-devfreq.ko \
      build/drivers/firmware/arm_scmi/vendors/qcom/qcom-generic-ext.ko
```

`LOCALVERSION` on the command line prevents the "+" that a changed tree adds. The build time and the disk use were not measured. The host has 70 GB free.

**Step 4. Install the kernel, the modules and the initramfs.**

```bash
cd ~/inference/ip549/kernel && V=7.2.2-jg1-memlat
sudo make -C src O="$PWD/build" LOCALVERSION=-jg1-memlat INSTALL_MOD_STRIP=1 modules_install
sudo install -m600 build/arch/arm64/boot/vmlinuz.efi /boot/vmlinuz-$V
sudo install -m600 build/System.map /boot/System.map-$V
sudo install -m644 build/.config /boot/config-$V
sudo dracut --force /boot/initrd.img-$V $V
sudo lsinitrd /boot/initrd.img-$V | grep -c "firmware/updates/qcom/x1p42100/LENOVO/91B6/."    # 11, as in the present initramfs
```

Do not use `make install`: it runs the hooks in `/etc/kernel/postinst.d` (kdump, symlinks, restart notice).

**Step 5. DTB: the present file plus one node.**

```bash
cd ~/inference/ip549/kernel && V=7.2.2-jg1-memlat
BASE=/boot/snap-purwa/7.2.2-jg-1-qcom-x1e/purwa-lenovo-ideacentre-mini-01q8x10.dtb
sha256sum $BASE        # 71c26e5830df85be63ab5eb84090916e1f99463eb71cd184d8fb57f26e481b2f
cat > memlat.dtso <<'EOF'
/dts-v1/;
/plugin/;
&{/firmware/scmi} {
	protocol@80 {
		reg = <0x80>;
	};
};
EOF
dtc -I dts -O dtb -o memlat.dtbo memlat.dtso
fdtoverlay -i $BASE -o purwa-lenovo-ideacentre-mini-01q8x10-memlat.dtb memlat.dtbo
fdtget -l purwa-lenovo-ideacentre-mini-01q8x10-memlat.dtb /firmware/scmi     # protocol@13 and protocol@80
fdtget -t x purwa-lenovo-ideacentre-mini-01q8x10-memlat.dtb /firmware/scmi/protocol@80 reg    # 80
diff <(dtc -I dtb -O dts -s $BASE 2>/dev/null) \
     <(dtc -I dtb -O dts -s purwa-lenovo-ideacentre-mini-01q8x10-memlat.dtb 2>/dev/null)
#   only the new node: stop if there are other lines
sudo install -d /boot/snap-purwa/$V
sudo install -m644 purwa-lenovo-ideacentre-mini-01q8x10-memlat.dtb /boot/snap-purwa/$V/
```

**Step 6. Second boot entry. The default does not change.**

```bash
sudo cp -a /boot/grub/grub.cfg /boot/grub/grub.cfg.pre-ip549
sudo sed \
  -e "s/7\.2\.2-jg-1-qcom-x1e/7.2.2-jg1-memlat/g" \
  -e "s/--id 'snap-purwa-7\.2\.2-jg-1'/--id 'snap-purwa-7.2.2-jg1-memlat'/" \
  -e "s#purwa-lenovo-ideacentre-mini-01q8x10\.dtb#purwa-lenovo-ideacentre-mini-01q8x10-memlat.dtb#" \
  -e "s/modprobe\.blacklist=gpi/modprobe.blacklist=gpi,scmi_qcom_memlat_devfreq/" \
  /etc/grub.d/41_snap_purwa | sudo tee /etc/grub.d/42_snap_purwa_memlat >/dev/null
sudo chmod 755 /etc/grub.d/42_snap_purwa_memlat
sudo cat /etc/grub.d/42_snap_purwa_memlat
#   linux /boot/vmlinuz-7.2.2-jg1-memlat ... stubble.dtb_override=false ... modprobe.blacklist=gpi,scmi_qcom_memlat_devfreq
#   initrd /boot/initrd.img-7.2.2-jg1-memlat
#   devicetree /boot/snap-purwa/7.2.2-jg1-memlat/purwa-lenovo-ideacentre-mini-01q8x10-memlat.dtb
sudo update-grub
sudo grub-script-check /boot/grub/grub.cfg && echo SYNTAX-OK
sudo grep -n 'set default=' /boot/grub/grub.cfg                # still: set default="snap-purwa-7.2.2-jg-1"
sudo grep -c "snap-purwa-7.2.2-jg1-memlat" /boot/grub/grub.cfg # 1
```

The blacklist stops a load by alias only. A load by name still works. It makes sure that the boot is the control.

**Step 7. One boot into the new entry.**

```bash
sudo systemctl stop snap-qwen4                       # SIGTERM only; never kill the server or npud
sudo grub-reboot snap-purwa-7.2.2-jg1-memlat
sudo grub-editenv /boot/grub/grubenv list            # next_entry=snap-purwa-7.2.2-jg1-memlat
sudo systemctl reboot
```

If the host does not come back in 5 minutes: cycle its smart plug. It then starts `snap-purwa-7.2.2-jg-1`.

**Step 8. After the boot: control state, memlat off.**

```bash
uname -r                                             # 7.2.2-jg1-memlat
ls /proc/device-tree/firmware/scmi/ | grep protocol  # protocol@13 protocol@80
sudo grub-editenv /boot/grub/grubenv list            # no next_entry: a reset now starts the present kernel
sudo dmesg | grep -i -E "scmi|memlat"
#   expected: "SCMI Protocol v<x>.<y> '<vendor>:<sub-vendor>' Firmware version 0x..."
#             The vendor must be "Qualcomm": the protocol module is matched on this name (.vendor_id in patch 2322).
#   fault:    "SCMI protocol 128 not implemented"  -> the firmware has no protocol 0x80: stop, go to step 11
lsmod | grep -E "memlat|generic_ext"                 # nothing
ls /sys/class/devfreq                                # 3d00000.gpu only
```

Then measure the read rates of `BANDWIDTH.md`. This is the control for "new build, memlat off". It must be near 89 GB/s.

**Step 9. Start memlat and prove that it runs.**

```bash
sudo modprobe qcom_generic_ext && sudo modprobe scmi_qcom_memlat_devfreq
ls /sys/class/devfreq                                # ddr  ddr-qos  llcc  3d00000.gpu
sudo dmesg | grep -i -E "scmi|memlat"
#   fault on the 8-core chip: "failed to configure monitor mon_2" (or mon_3) and no new devfreq devices
for d in ddr llcc ddr-qos; do
  echo "$d $(cat /sys/class/devfreq/$d/governor) $(cat /sys/class/devfreq/$d/cur_freq)"
done                                                 # governor "remote"; idle values, for example ddr 547000000, llcc 300000000, ddr-qos 1
```

Then, under the 8-thread read test: read `cur_freq` again. Values that prove the scaling: `ddr` up to 4224000000, `llcc` up to 1066000000, `ddr-qos` 100. Record the three values with the read rate. `trans_stat` does not change with patch 2997; use `cur_freq`.
Run CPU tests first. Run iGPU load only after the CPU tests are clean: the one known reset was under GPU load.

**Step 10. Stop memlat before each restart.**

```bash
sudo modprobe -r scmi_qcom_memlat_devfreq            # .remove sends MEMLAT_STOP_TIMER
ls /sys/class/devfreq                                # 3d00000.gpu only
sudo dmesg | tail -5                                 # no "failed to stop memory group timer"
sudo systemctl reboot                                # no grub-reboot: this starts snap-purwa-7.2.2-jg-1
```

After the restart: `uname -r` is `7.2.2-jg-1-qcom-x1e`; `sudo dmesg | grep -i -E "gmu|a6xx|adreno|scmi"` has no timeout line; `/dev/dri/renderD128` exists; the lane starts. This is the "clean warm boot back into the stock kernel" of the IP-549 gate.

**Step 11. Removal (on approval).**

```bash
V=7.2.2-jg1-memlat
sudo rm /etc/grub.d/42_snap_purwa_memlat && sudo update-grub
sudo rm /boot/vmlinuz-$V /boot/initrd.img-$V /boot/System.map-$V /boot/config-$V
sudo rm -r /boot/snap-purwa/$V /lib/modules/$V
```

**Options that were looked at and not chosen.**

- Early gate with no kernel build: a second entry with the present kernel and only the changed DTB. The built-in SCMI core then prints "SCMI protocol 128 not implemented" or not. It costs one more restart. Step 8 gives the same answer.
- Driver built in (`=y`), as omarchy does: memlat starts at each boot and cannot be stopped before a restart.
- Debian packages by `make bindeb-pkg`: it needs `DPKG_FLAGS=-d` (no debhelper on the host), and the install runs all kernel hooks. Use it for a roll-out to three hosts, not for step 0.
- The GPU fix `2294`: it applies to the tag. Leave it out of the first build, so that memlat is the only change. Add it if a GMU timeout appears.

## 7. Unknowns and risks

Unknowns:

1. **8-core masks.** If the Purwa firmware accepts monitor masks 0xf00 and 0xfff with group mask 0xff. The protocol text says "must be a subset". Step 9 shows it. A fallback is a small table of our own for this board (two cluster monitors 0xf and 0xf0, compute monitor 0xff, matched on `lenovo,purwa-ideacentre-mini-01q8x10`). It is not written and not tested.
2. **Protocol 0x80 in Lenovo's firmware.** The CPUCP firmware is part of the machine's firmware. No source says that this Lenovo build has protocol 0x80. Step 8 shows it.
3. **The gain.** The Snap reads 89 GB/s without memlat; the 12-core laptops read 49 to 51 GB/s without it. The start state of the cache controller clock on the Snap is not known, so the gain is not known.
4. **Top levels at 2.976 GHz.** How the firmware selects a row of the frequency map. If it uses the highest row at or below the CPU frequency, this chip never reaches DDR 4224 MHz, LLCC 1066 MHz or QoS level 1 with the hamoa table.
5. **The build.** The patches were applied but not compiled on this tree. Build time and disk use were not measured.
6. **`modprobe -r`.** The unload path was not seen in any public test. The bus levels after `MEMLAT_STOP_TIMER` are not documented.
7. **Warm restart after memlat.** No public test of a warm restart into a kernel without the node after the timers were stopped.
8. **The stubble switch** of the installed image (section 1). It does not change the procedure.
9. **DTB commands.** `dtc` and `fdtoverlay` are on the host (`dtc 1.7.2`), but the overlay commands were not run. The three checks in step 5 are the proof.

Risks:

1. **Reset under GPU load.** One laptop model, cause not known, no fix shown. The Snaps have no display load, but an iGPU prefill test is GPU load. A reset during a lane run loses the requests in flight.
2. **No stop at shutdown.** A crash or a forced restart with memlat on cannot send the stop. The reporter's theory is that the timers then run into the next boot after a warm restart. A power cycle by the smart plug is a cold boot.
3. **Refused upstream.** The driver will not come with a kernel update. Each new kernel for the Snaps needs these patches again, and the interface in the kernel can change. The firmware interface does not change.
4. **Second kernel on a serving host.** `update-grub` also runs when Ubuntu installs a kernel update. The default stays, because it is an id. The plain `Ubuntu` menu entries (no `devicetree` line) also list the new kernel; they are not the default.
5. **Not a stubble image.** The new kernel cannot find its DTB by itself. Its entry must always have the `devicetree` line.
6. **Heat and power.** Higher cache and memory clocks under load. One laptop reached 98 °C in thread sweeps with memlat (omarchy issue 18254). The Snaps' thermal margin with memlat is not measured.
7. **A fault in the driver** is a fault in the kernel. The gate of IP-549 step 0d (24 hours of lane load, no SCMI or GPU fault, clean warm restart) stays necessary before the other two Snaps.
