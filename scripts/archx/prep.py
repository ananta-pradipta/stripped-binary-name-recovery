"""Ground truth + stripped copies for the cross-architecture set. Protocol (as LineageBench): every defined, sized
FUNC symbol in .symtab, one name per entry address, excluding names exported in .dynsym (linker-visible)."""
import os, json, subprocess, collections
from elftools.elf.elffile import ELFFile
B = os.path.expanduser('~/arm_xbuild'); out = open(f'{B}/eval/gt.jsonl', 'w'); stats = collections.Counter()
for f in sorted(os.listdir(f'{B}/out')):
    pkg, prog, arch, opt = f.split('_')[0], f.split('_')[1], f.split('_')[-2], f.split('_')[-1]
    if arch == '64': arch = 'x86_64'  # name like ..._x86_64_O2
    parts = f.rsplit('_', 2); arch = parts[1] if parts[1] in ('aarch64',) else 'x86_64'
    p = f'{B}/out/{f}'
    with open(p, 'rb') as fh:
        e = ELFFile(fh); dyn = set()
        ds = e.get_section_by_name('.dynsym')
        if ds:
            for s in ds.iter_symbols():
                if s['st_shndx'] != 'SHN_UNDEF' and s.name: dyn.add(s.name)
        st = e.get_section_by_name('.symtab'); base = min(sg['p_vaddr'] for sg in e.iter_segments() if sg['p_type'] == 'PT_LOAD')
        by = {}
        for s in st.iter_symbols():
            if s['st_info']['type'] != 'STT_FUNC' or s['st_shndx'] == 'SHN_UNDEF' or s['st_size'] == 0 or not s.name: continue
            a = s['st_value']
            if a not in by or (s['st_info']['bind'] == 'STB_GLOBAL' and by[a][1] != 'STB_GLOBAL'): by[a] = (s.name, s['st_info']['bind'])
    bid = f
    rows = []
    for a, (n, _) in sorted(by.items()):
        if n in dyn: stats['linker_visible'] += 1; continue
        rows.append({'binary': bid, 'entry_addr': hex(a), 'name': n, 'package': pkg, 'arch': arch, 'opt': opt})
    for r in rows: out.write(json.dumps(r) + '\n')
    stats['functions'] += len(rows); stats['binaries'] += 1
    open(f'{B}/eval/addrs/{bid}.addrs', 'w').write('\n'.join(r['entry_addr'] for r in rows) + '\n')
    open(f'{B}/eval/bases/{bid}', 'w').write(hex(base))
    subprocess.run(['llvm-strip-14', '--strip-all', '-o', f'{B}/eval/stripped/{bid}', p], check=True)
print(dict(stats))
