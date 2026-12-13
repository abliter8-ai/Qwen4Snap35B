#!/usr/bin/env bash
# IP-549 step 0: installs the test kernel on a Snap as a SECOND boot entry. Run ON the Snap as root after
# kernel_build.sh ended with rc=0. The default entry (snap-purwa-7.2.2-jg-1) does not change.
# It adds: /boot/{vmlinuz,initrd.img,System.map,config}-$V, /lib/modules/$V, /boot/snap-purwa/$V/ (DTB with the one
# new node /firmware/scmi/protocol@80), /etc/grub.d/42_snap_purwa_memlat, and a copy /boot/grub/grub.cfg.pre-ip549.
# The memlat driver is a module and is kept from loading at boot, so the boot itself is a control with memlat off.
# The test entry masks snap-qwen4.service: the lane does not start by itself on the test kernel (it would join the pool).
# Removal: kernel_install.sh --remove
set -euo pipefail
V=7.2.2-jg1-memlat; K=$(getent passwd "${SUDO_USER:-$(id -un)}" | cut -d: -f6)/inference/ip549/kernel; ID=snap-purwa-7.2.2-jg1-memlat
BASE=/boot/snap-purwa/7.2.2-jg-1-qcom-x1e/purwa-lenovo-ideacentre-mini-01q8x10.dtb
if [ "${1:-}" = --remove ]; then
  [ "$(uname -r)" != "$V" ] || { echo "the test kernel is running: boot the present kernel first"; exit 1; }
  rm -f /etc/grub.d/42_snap_purwa_memlat; update-grub 2>&1 | tail -1
  rm -f /boot/vmlinuz-$V /boot/initrd.img-$V /boot/System.map-$V /boot/config-$V
  rm -r /boot/snap-purwa/$V /lib/modules/$V; echo removed; exit 0
fi
grep -q '^rc=0 ' $K/BUILD-DONE || { echo "no good build"; exit 1; }
[ "$(make -s -C $K/src O=$K/build LOCALVERSION=-jg1-memlat kernelrelease | tail -1)" = "$V" ] || { echo "kernel release is not $V"; exit 1; }
make -s -C $K/src O=$K/build LOCALVERSION=-jg1-memlat INSTALL_MOD_STRIP=1 modules_install
install -m600 $K/build/arch/arm64/boot/vmlinuz.efi /boot/vmlinuz-$V
install -m600 $K/build/System.map /boot/System.map-$V
install -m644 $K/build/.config /boot/config-$V
dracut --force /boot/initrd.img-$V $V 2>&1 | tail -2
echo "board firmware files in the initramfs: $(lsinitrd /boot/initrd.img-$V | grep -c 'firmware/updates/qcom/x1p42100/LENOVO/91B6/.') (present initramfs: $(lsinitrd /boot/initrd.img-7.2.2-jg-1-qcom-x1e | grep -c 'firmware/updates/qcom/x1p42100/LENOVO/91B6/.'))"
# DTB = the present file plus one node
[ "$(sha256sum $BASE | cut -d' ' -f1)" = 71c26e5830df85be63ab5eb84090916e1f99463eb71cd184d8fb57f26e481b2f ]
T=$(mktemp -d); cd "$T"
printf '/dts-v1/;\n/plugin/;\n&{/firmware/scmi} {\n\tprotocol@80 {\n\t\treg = <0x80>;\n\t};\n};\n' > memlat.dtso
dtc -I dts -O dtb -o memlat.dtbo memlat.dtso 2>/dev/null
fdtoverlay -i $BASE -o memlat.dtb memlat.dtbo
echo "scmi children: $(fdtget -l memlat.dtb /firmware/scmi | tr '\n' ' ') reg: $(fdtget -t x memlat.dtb /firmware/scmi/protocol@80 reg)"
echo "device tree lines that differ from the present file:"
diff <(dtc -I dtb -O dts -s $BASE 2>/dev/null) <(dtc -I dtb -O dts -s memlat.dtb 2>/dev/null) || true
install -d /boot/snap-purwa/$V
install -m644 memlat.dtb /boot/snap-purwa/$V/purwa-lenovo-ideacentre-mini-01q8x10-memlat.dtb
# second boot entry
[ -f /boot/grub/grub.cfg.pre-ip549 ] || cp -a /boot/grub/grub.cfg /boot/grub/grub.cfg.pre-ip549
sed -e "s/7\.2\.2-jg-1-qcom-x1e/$V/g" -e "s/--id 'snap-purwa-7\.2\.2-jg-1'/--id '$ID'/" \
    -e "s#purwa-lenovo-ideacentre-mini-01q8x10\.dtb#purwa-lenovo-ideacentre-mini-01q8x10-memlat.dtb#" \
    -e "s/modprobe\.blacklist=gpi/modprobe.blacklist=gpi,scmi_qcom_memlat_devfreq,qcom_generic_ext systemd.mask=snap-qwen4.service/" \
    /etc/grub.d/41_snap_purwa > /etc/grub.d/42_snap_purwa_memlat
chmod 755 /etc/grub.d/42_snap_purwa_memlat
grep -E "menuentry|linux |initrd |devicetree " /etc/grub.d/42_snap_purwa_memlat
for f in /boot/vmlinuz-$V /boot/initrd.img-$V /boot/snap-purwa/$V/purwa-lenovo-ideacentre-mini-01q8x10-memlat.dtb; do [ -s $f ] || { echo "missing $f"; exit 1; }; done
update-grub 2>&1 | tail -1
grub-script-check /boot/grub/grub.cfg && echo SYNTAX-OK
grep -n 'set default=' /boot/grub/grub.cfg
echo "entries with the new id: $(grep -c "$ID" /boot/grub/grub.cfg)"; grub-editenv /boot/grub/grubenv list
