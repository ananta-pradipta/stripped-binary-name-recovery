# Cohort B (expanded zero-shot ARM64 evaluation): pre-registered eligibility rules
Written 2026-10-02 03:30 ET, before any Cohort B build or HyDRA inference.

1. C package (or C binaries of a package) absent from all 119 LineageBench packages and from Cohort A; not a version/fork of a LineageBench package.
2. Far transfer under the LineageBench rules, computed after ground-truth extraction and BEFORE inference: max name-set Jaccard with any training package < 0.35 and verbatim-name overlap with training < 60%. Packages failing this are excluded as RST, not by performance.
3. Same source version builds for x86-64 and ARM64 with the same compiler (zig cc / clang 21.1, glibc 2.31 target) at O0 and O2, without vendoring a LineageBench package (e.g. zlib, sqlite, lua, openssl, pcre2, libxml2, expat).
4. Linux ELF; stripped with llvm-strip --strip-all; ground truth from the unstripped build's .symtab (defined, sized FUNC); linker-visible (.dynsym-exported) names removed.
5. At least 20 protocol functions per package (summed over its binaries, x86-64 O2).
6. Ghidra 11.2.1 (same headless settings) decompiles both builds.
7. Inclusion is decided only by rules 1-6. No package is added or removed after inference. Build failures are recorded.
8. Frozen system: adopted checkpoint, x86-64 training index, paper router recipe; nothing fitted on ARM64.
9. Primary analysis: functions matched across x86-64 and ARM64 (package, program, opt, symbol); package is the bootstrap unit; Cohort A, Cohort B and combined reported separately.

Candidate list (attempted in this order; domain in brackets):
xxhash[hashing] tomlc99[parser] hoedown[markdown] md4c[markdown] yajl[json] json-c[json] brotli[compression] clzip[compression]
cabextract[compression] unzip[compression] tinyscheme[interpreter] kilo[editor] dtach[terminal] abduco[terminal] tinycdb[database]
unqlite[database] monocypher[crypto] argon2[crypto] rhash[hashing] figlet[text] tre[regex] mxml[xml] libconfig[config parser]
giflib[image] lame[audio] opus[audio] flac[audio] nasm[assembler] yasm[assembler] chibicc[compiler] samurai[build tool]
diffstat[text] inotify-tools[system] traceroute[network] msmtp[network] ngircd[network] tinyproxy[network] dnsmasq[network]
socat[network] iperf3[network] c-ares[network] mosquitto[network] civetweb[web server] wolfssl[crypto/TLS] oniguruma[regex]
dosfstools[filesystem] mtools[filesystem]
