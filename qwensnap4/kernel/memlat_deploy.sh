#!/usr/bin/env bash
# IP-549: puts the Snap kernel with Qualcomm's memory governor (memlat) into service. Run ON a Snap as root.
# The kernel is built once (kernel_prep.sh, kernel_build.sh, kernel_install.sh on snap3). This script moves the built
# files to the other Snaps and makes one production boot entry. The present kernel and its entry stay as the rollback.
#   pack             on the build host: writes $T (kernel, modules, device tree) and its SHA-256
#   install [tar]    installs the files, builds the initramfs, writes the boot entry and the governor unit.
#                    The default entry does not change.
#   try              the next restart (one time only) starts the new entry
#   default          makes the new entry the default. Run it on the new kernel after a good one-time boot.
#   stock            rollback: the present kernel is the default again (then restart)
#   status
# The governor is two modules. They are kept from loading by themselves (same as in the tests) and
# snap-memlat.service loads them before the lane starts. The unit does nothing on the present kernel.
set -euo pipefail
V=7.2.2-jg1-memlat; OLD=7.2.2-jg-1-qcom-x1e; ID=snap-purwa-7.2.2-jg1-memlat; OLDID=snap-purwa-7.2.2-jg-1
T=$(getent passwd "${SUDO_USER:-$(id -un)}" | cut -d: -f6)/inference/ip549/memlat-$V.tar
DTB=/boot/snap-purwa/$V/purwa-lenovo-ideacentre-mini-01q8x10-memlat.dtb
BASE=/boot/snap-purwa/$OLD/purwa-lenovo-ideacentre-mini-01q8x10.dtb
CFG=/etc/default/grub.d/99-snap-purwa.cfg
status() {
  echo "kernel: $(uname -r)   default: $(grep -o 'set default="[^$"]*"' /boot/grub/grub.cfg | head -1)   next: $(grub-editenv /boot/grub/grubenv list | tr '\n' ' ')"
  echo "modules: $(lsmod | grep -cE '^(scmi_qcom_memlat_devfreq|qcom_generic_ext) ') of 2   snap-memlat: $(systemctl is-active snap-memlat.service 2>/dev/null || true)   lane: $(systemctl is-active snap-qwen4.service 2>/dev/null || true)"
  for d in ddr llcc ddr-qos; do [ -e /sys/class/devfreq/$d/governor ] && echo "  $d: governor $(cat /sys/class/devfreq/$d/governor), now $(cat /sys/class/devfreq/$d/cur_freq), limits $(cat /sys/class/devfreq/$d/min_freq) to $(cat /sys/class/devfreq/$d/max_freq)"; done; true
}
case "${1:-status}" in
  pack)
    tar -cf "$T" --exclude="lib/modules/$V/build" --exclude="lib/modules/$V/source" -C / \
      lib/modules/$V boot/vmlinuz-$V boot/System.map-$V boot/config-$V "${DTB#/}"
    sha256sum "$T" | tee "$T.sha256"; ls -la "$T" ;;
  install)
    tarf=${2:-$T}
    [ "$(sha256sum $BASE | cut -d' ' -f1)" = 71c26e5830df85be63ab5eb84090916e1f99463eb71cd184d8fb57f26e481b2f ] || { echo "this host has a different device tree"; exit 1; }
    [ -f /etc/grub.d/41_snap_purwa ] && grep -q "$OLDID" "$CFG" || { echo "this host does not have the expected boot entry"; exit 1; }
    if [ "$(uname -r)" != "$V" ]; then tar -xf "$tarf" -C / --no-same-owner; depmod "$V"; fi
    [ -s /boot/initrd.img-$V ] || dracut --force /boot/initrd.img-$V $V 2>&1 | tail -2
    echo "board firmware files in the initramfs: $(lsinitrd /boot/initrd.img-$V | grep -c 'firmware/updates/qcom/x1p42100/LENOVO/91B6/.') (present initramfs: $(lsinitrd /boot/initrd.img-$OLD | grep -c 'firmware/updates/qcom/x1p42100/LENOVO/91B6/.'))"
    [ "$(fdtget -t x $DTB /firmware/scmi/protocol@80 reg)" = 80 ]
    [ -f /boot/grub/grub.cfg.pre-ip549 ] || cp -a /boot/grub/grub.cfg /boot/grub/grub.cfg.pre-ip549
    sed -e "s/${OLD//./\\.}/$V/g" -e "s/--id '$OLDID'/--id '$ID'/" \
        -e "s#purwa-lenovo-ideacentre-mini-01q8x10\.dtb#purwa-lenovo-ideacentre-mini-01q8x10-memlat.dtb#" \
        -e "s/modprobe\.blacklist=gpi/modprobe.blacklist=gpi,scmi_qcom_memlat_devfreq,qcom_generic_ext/" \
        /etc/grub.d/41_snap_purwa > /etc/grub.d/42_snap_purwa_memlat
    chmod 755 /etc/grub.d/42_snap_purwa_memlat
    grep -E "menuentry|linux |initrd |devicetree " /etc/grub.d/42_snap_purwa_memlat
    for f in /boot/vmlinuz-$V /boot/initrd.img-$V $DTB /lib/modules/$V/kernel/drivers/devfreq/scmi-qcom-memlat-devfreq.ko*; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
    cat > /etc/systemd/system/snap-memlat.service <<'EOF'
[Unit]
Description=Qualcomm memory governor (memlat) for the Snap Qwen4 lane (IP-549)
ConditionPathExists=/sys/firmware/devicetree/base/firmware/scmi/protocol@80
ConditionPathExistsGlob=/lib/modules/%v/kernel/drivers/devfreq/scmi-qcom-memlat-devfreq.ko*
Before=snap-qwen4.service

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/sbin/modprobe -a qcom_generic_ext scmi_qcom_memlat_devfreq

[Install]
WantedBy=multi-user.target
EOF
    systemctl daemon-reload; systemctl enable snap-memlat.service 2>&1 | tail -1
    update-grub 2>&1 | tail -1; grub-script-check /boot/grub/grub.cfg && echo SYNTAX-OK
    echo "entries with the new id: $(grep -c -- "--id '$ID'" /boot/grub/grub.cfg)"; status ;;
  try) grub-reboot "$ID"; grub-editenv /boot/grub/grubenv list ;;
  default)
    [ "$(uname -r)" = "$V" ] && [ "$(cat /sys/class/devfreq/ddr/governor)" = remote ] || { echo "run this on the new kernel with the governor loaded"; exit 1; }
    [ -f $CFG.pre-ip549 ] || cp -a $CFG $CFG.pre-ip549
    sed -i "s/^GRUB_DEFAULT=.*/GRUB_DEFAULT='$ID'/" $CFG; update-grub 2>&1 | tail -1; grub-script-check /boot/grub/grub.cfg && echo SYNTAX-OK; status ;;
  stock) sed -i "s/^GRUB_DEFAULT=.*/GRUB_DEFAULT='$OLDID'/" $CFG; update-grub 2>&1 | tail -1; status ;;
  status) status ;;
esac
