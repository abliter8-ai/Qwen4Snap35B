#!/usr/bin/env python3
"""IP-549 step 0: gives the memlat driver a table for the 8-core Purwa board (Lenovo IdeaCentre Mini 01Q8X10).

The driver (drivers/devfreq/scmi-qcom-memlat-devfreq.c, RFC v8) has only the 12-core table: monitors on CPUs 0-3, 4-7,
8-11 and a compute monitor on CPUs 0-11. This board has CPUs 0-7 in two clusters. The script copies the 12-core table,
removes the monitors of CPUs 8-11, sets the compute monitor to CPUs 0-7 and matches the copy on the board's own
compatible string (the first string of the root node, so it wins over qcom,x1e80100).

usage: purwa_table.py <path to scmi-qcom-memlat-devfreq.c> [top_cpu_mhz]
top_cpu_mhz (optional): the CPU frequency of the last row of each frequency map (3860 in the 12-core table). This chip
has a maximum of 2957 MHz; 2900 lets the top memory levels be reached if the firmware uses the highest row at or below
the CPU frequency. Without the argument the rows are not changed.
The script refuses a file that already has the table."""
import re, sys

p = sys.argv[1]; top = sys.argv[2] if len(sys.argv) > 2 else None
s = open(p).read()
assert 'purwa_memory_cfg' not in s, 'already patched'
head = 'static const struct scmi_qcom_memory_cfg hamoa_memory_cfg[] = {\n'
a = s.index(head); b = s.index('\n};\n', a) + len('\n};\n')
blk = s[a:b].replace('hamoa_memory_cfg', 'purwa_memory_cfg')
# one memory entry = "\t{\n ... \n\t},\n"; one monitor = "\t\t\t{\n ... \n\t\t\t},\n"
mem_re = re.compile(r'\t\{\n(?:(?!\t\},?\n).*\n)*\t\},?\n')
mon_re = re.compile(r'\t\t\t\{\n(?:(?!\t\t\t\},?\n).*\n)*\t\t\t\},?\n')
def fix_mem(m):
    e = m.group(0); mons = mon_re.findall(e)
    keep = [x for x in mons if '.cpu_mask = 0xf00,' not in x]
    assert len(mons) - len(keep) == 1, 'expected one monitor for CPUs 8-11 per memory type'
    for x in mons:
        if x not in keep: e = e.replace(x, '')
    e = e.replace('.cpu_mask = 0xfff,', '.cpu_mask = 0xff,')
    e, n = re.subn(r'\.monitor_cnt = \d+,', f'.monitor_cnt = {len(keep)},', e); assert n == 1
    return e
blk, n = mem_re.subn(fix_mem, blk); assert n == 3, f'{n} memory types, expected ddr, llcc, ddr-qos'
assert '0xf00' not in blk and '0xfff' not in blk
if top: blk, n = re.subn(r'\.cpu_freq_mhz = 3860,', f'.cpu_freq_mhz = {int(top)},', blk); assert n > 0
data_head = 'static const struct scmi_qcom_memlat_cfg_data hamoa_memlat_data = {\n'
c = s.index(data_head); d = s.index('\n};\n', c) + len('\n};\n')
data = s[c:d].replace('hamoa_memlat_data', 'purwa_memlat_data').replace('hamoa_memory_cfg', 'purwa_memory_cfg')
match = '\t{ .compatible = "qcom,x1e80100", .data = &hamoa_memlat_data },\n'
assert s.count(match) == 1
s = s[:b] + '\n/* IP-549: 8-core Purwa board, two clusters of four CPUs */\n' + blk + s[b:d] + '\n' + data + s[d:]
s = s.replace(match, '\t{ .compatible = "lenovo,purwa-ideacentre-mini-01q8x10", .data = &purwa_memlat_data },\n' + match)
open(p, 'w').write(s)
print('purwa table added;', 'top row', top or 'unchanged')
