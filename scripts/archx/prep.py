"""Ground truth + stripped copies for the cross-architecture set. Protocol (as LineageBench): every defined, sized
FUNC symbol in .symtab, one name per entry address, excluding names exported in .dynsym (linker-visible)."""
import os, json, subprocess, collections
from elftools.elf.elffile import ELFFile
import sys
ARCHES = sys.argv[1].split(','); EV = sys.argv[2]
B = os.path.expanduser('~/arm_xbuild'); os.makedirs(f'{B}/{EV}/stripped', exist_ok=True); os.makedirs(f'{B}/{EV}/addrs', exist_ok=True); os.makedirs(f'{B}/{EV}/bases', exist_ok=True)
out = open(f'{B}/{EV}/gt.jsonl', 'w'); stats = collections.Counter()
for f in sorted(os.listdir(f'{B}/out')):
    pkg, prog, opt = f.split('_')[0], f.split('_')[1], f.split('_')[-1]
    arch = next(a for a in ('x86_64', 'aarch64', 'riscv64', 'mips64el') if f.endswith('_' + a + '_' + opt))
    if arch not in ARCHES: continue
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
    open(f'{B}/{EV}/addrs/{bid}.addrs', 'w').write('\n'.join(r['entry_addr'] for r in rows) + '\n')
    open(f'{B}/{EV}/bases/{bid}', 'w').write(hex(base))
    subprocess.run(['llvm-strip-14', '--strip-all', '-o', f'{B}/{EV}/stripped/{bid}', p], check=True)
print(dict(stats))
