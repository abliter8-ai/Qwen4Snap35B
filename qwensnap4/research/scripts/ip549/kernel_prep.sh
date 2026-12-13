#!/usr/bin/env bash
# IP-549 step 0: source, driver patches and config for the Snap kernel with Qualcomm's memory-latency governor (memlat).
# Run ON the Snap as the normal user. It writes only below ~/inference/ip549/kernel. Procedure and sources:
# qwensnap4/kernel/STEP0-PREP.md (steps 1 and 2). The build is kernel_build.sh.
set -euo pipefail
K=~/inference/ip549/kernel; mkdir -p "$K/patches" "$K/build"; cd "$K"
[ -d src/.git ] || git clone -q --depth 1 --branch jg/ubuntu-qcom-x1e-7.2.2-jg-1 https://github.com/jglathe/linux_ms_dev_kit.git src
[ "$(git -C src rev-parse HEAD)" = 87bcf07d1ed79960c0f2e769ada5b8b05fd35c48 ] || { echo "wrong source commit"; exit 1; }
B=https://raw.githubusercontent.com/omacom/omarchy-pkgs/55214f394697556f30f6429e6f7fabd5db8ea144/pkgbuilds/linux-omarchy-aarch64
cd patches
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
for f in $(awk '{print $2}' SHA256SUMS); do [ -f "$f" ] || curl -fsSLO "$B/$f"; done
sha256sum -c --quiet SHA256SUMS
cd ..
if [ ! -f src/drivers/devfreq/scmi-qcom-memlat-devfreq.c ]; then
  for p in 2320 2321 2322 2323 2324 2325 2326 2997; do git -C src apply "$K"/patches/$p-*.patch; done
fi
ls src/drivers/devfreq/scmi-qcom-memlat-devfreq.c src/drivers/devfreq/governor_remote.c \
   src/drivers/firmware/arm_scmi/vendors/qcom/qcom-generic-ext.c src/include/linux/scmi_qcom_protocol.h
grep -c "polling_ms = 0" src/drivers/devfreq/scmi-qcom-memlat-devfreq.c
# config: the installed config plus the three options of the patch set
cp /boot/config-7.2.2-jg-1-qcom-x1e build/.config
make -s -C src O="$K/build" olddefconfig
# BUILTIN_MODULE_RANGES is switched off: it needs gawk (not on the Snaps) and only writes a lookup file for tracing tools
src/scripts/config --file build/.config -m QCOM_SCMI_GENERIC_EXT -e DEVFREQ_GOV_REMOTE -m SCMI_QCOM_MEMLAT_DEVFREQ \
  -d BUILTIN_MODULE_RANGES --set-str VERSION_SIGNATURE "Ubuntu 7.2.2-jg1-memlat 7.2.2"
make -s -C src O="$K/build" olddefconfig
grep -E "CONFIG_(QCOM_SCMI_GENERIC_EXT|DEVFREQ_GOV_REMOTE|SCMI_QCOM_MEMLAT_DEVFREQ)=" build/.config
echo "config lines that differ from the installed kernel:"
diff <(grep -v '^#' /boot/config-7.2.2-jg-1-qcom-x1e | sort) <(grep -v '^#' build/.config | sort) || true
