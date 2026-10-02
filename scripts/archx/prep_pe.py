"""Ground truth + stripped copies for Windows PE builds. Protocol: DWARF subprograms with a low_pc in the unstripped
build (DWARF is emitted for labels only and removed by llvm-strip), one name per entry address, excluding names in the
PE export table (the PE analogue of linker-visible names)."""
import os, re, json, struct, subprocess, sys, collections
B = os.path.expanduser('~/arm_xbuild/win'); EV = f'{B}/{sys.argv[1] if len(sys.argv) > 1 else "eval"}'
for d in ('stripped', 'addrs', 'bases'): os.makedirs(f'{EV}/{d}', exist_ok=True)
out = open(f'{EV}/gt.jsonl', 'w'); st = collections.Counter()
for f in sorted(os.listdir(f'{B}/out')):
    p = f'{B}/out/{f}'; pkg, prog, opt = f.split('_')[0], f.split('_')[1], f.split('_')[-1]
    d = open(p, 'rb').read(); pe = struct.unpack_from('<I', d, 0x3c)[0]; base = struct.unpack_from('<Q', d, pe + 24 + 24)[0]
    exp = set(re.findall(r'^\s+\d+\s+0x[0-9a-f]+\s+(\S+)\s*$', subprocess.run(['llvm-objdump-14', '-p', p], capture_output=True, text=True).stdout, re.M))
    txt = subprocess.run(['llvm-dwarfdump-14', '--debug-info', p], capture_output=True, text=True).stdout
    by = {}
    for blk in re.split(r'\n(?=0x[0-9a-f]+:\s+DW_TAG_)', txt):
        if 'DW_TAG_subprogram' not in blk.split('\n', 1)[0]: continue
        lo = re.search(r'DW_AT_low_pc\s+\(0x([0-9a-f]+)\)', blk)
        nm = re.search(r'DW_AT_linkage_name\s+\("([^"]+)"\)', blk) or re.search(r'DW_AT_name\s+\("([^"]+)"\)', blk) or re.search(r'DW_AT_abstract_origin\s+\(0x[0-9a-f]+ "([^"]+)"\)', blk)
        if lo and nm and int(lo.group(1), 16) > 0: by.setdefault(int(lo.group(1), 16), nm.group(1))
    rows = []
    for a, n in sorted(by.items()):
        if n in exp: st['exported'] += 1; continue
        rows.append({'binary': f, 'entry_addr': hex(a), 'name': n, 'package': pkg, 'arch': 'win64', 'opt': opt})
    for r in rows: out.write(json.dumps(r) + '\n')
    st['functions'] += len(rows); st['binaries'] += 1
    open(f'{EV}/addrs/{f}.addrs', 'w').write('\n'.join(r['entry_addr'] for r in rows) + '\n'); open(f'{EV}/bases/{f}', 'w').write(hex(base))
    subprocess.run(['llvm-strip-14', '--strip-all', '-o', f'{EV}/stripped/{f}', p], check=True)
print(dict(st))
