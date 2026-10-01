import sys, itertools
src, n, outpfx = sys.argv[1], int(sys.argv[2]), sys.argv[3]
lines=open(src).readlines(); k=(len(lines)+n-1)//n
for i in range(n): open(f'{outpfx}_{i}.jsonl','w').writelines(lines[i*k:(i+1)*k])
print(len(lines), 'rows ->', n, 'shards of', k)
