#!/bin/bash
# usage: build.sh ARCH OPT  -> binaries in out/<pkg>_<bin>_<arch>_<opt>
ARCH=$1; OPT=$2; B=~/arm_xbuild; export PATH=$B/bin:$PATH
CC="$B/bin/zcc-$ARCH"; CF="-$OPT -fno-sanitize=all -fno-omit-frame-pointer"
case $ARCH in mips64el) HOST=mips64el-linux-gnuabi64;; *) HOST=$ARCH-linux-gnu;; esac; W=$B/work/${ARCH}_$OPT; rm -rf $W; mkdir -p $W $B/out; LOG=$B/logs/${ARCH}_$OPT; mkdir -p $LOG
put(){ cp "$2" "$B/out/$1_${ARCH}_${OPT}" && echo "OK $1_${ARCH}_${OPT}"; }
cpsrc(){ cp -r $B/src/$1 $W/$2; cd $W/$2; }
( cpsrc mujs-1.3.5 mujs; $CC $CF -o mujs main.c one.c -lm >$LOG/mujs 2>&1 && put mujs_mujs mujs ) 
( cpsrc duktape-2.7.0 duk; $CC $CF -Isrc -o duk src/duktape.c examples/cmdline/duk_cmdline.c -lm >$LOG/duk 2>&1 && put duktape_duk duk )
( cpsrc zopfli-zopfli-1.0.3 zop; $CC $CF -o zopfli src/zopfli/{blocksplitter,cache,deflate,gzip_container,hash,katajainen,lz77,squeeze,tree,util,zlib_container,zopfli_lib,zopfli_bin}.c -lm >$LOG/zopfli 2>&1 && put zopfli_zopfli zopfli )
( cpsrc darkhttpd-1.16 dark; $CC $CF -o darkhttpd darkhttpd.c >$LOG/dark 2>&1 && put darkhttpd_darkhttpd darkhttpd )
( cpsrc fzy-1.0 fzy; cp config.def.h src/config.h 2>/dev/null; $CC $CF -std=c99 -D_GNU_SOURCE -Isrc -o fzy src/fzy.c src/match.c src/tty.c src/choices.c src/options.c src/tty_interface.c -lpthread >$LOG/fzy 2>&1 && put fzy_fzy fzy )
( cpsrc bearssl-0.6 bearssl; make -j8 CC="$CC" LD="$CC" LDDLL="$CC" CFLAGS="$CF -fPIC" build/brssl >$LOG/bearssl 2>&1 && put bearssl_brssl build/brssl )
( cpsrc xz-5.4.6 xz; CC="$CC" CFLAGS="$CF" ./configure --host=$HOST --disable-shared --disable-nls --disable-doc --disable-scripts --disable-lzmadec --disable-lzmainfo >$LOG/xz 2>&1 && make -j8 >>$LOG/xz 2>&1 && put xz_xz src/xz/xz )
( cpsrc bzip3-1.4.0 bzip3; CC="$CC" CFLAGS="$CF" ./configure --host=$HOST --disable-shared --disable-arch-native >$LOG/bzip3 2>&1 && make -j8 >>$LOG/bzip3 2>&1 && put bzip3_bzip3 bzip3 )
( cpsrc jo-1.9 jo; CC="$CC" CFLAGS="$CF" ./configure --host=$HOST >$LOG/jo 2>&1 && make -j8 jo >>$LOG/jo 2>&1 && put jo_jo jo )
( cpsrc dropbear-2024.86 dropbear; CC="$CC" CFLAGS="$CF" ./configure --host=$HOST --disable-zlib --disable-harden --disable-pam --disable-lastlog --disable-utmp --disable-utmpx --disable-wtmp --disable-wtmpx >$LOG/dropbear 2>&1 && make -j8 PROGRAMS="dropbear dbclient dropbearkey" >>$LOG/dropbear 2>&1 && put dropbear_dropbear dropbear && put dropbear_dbclient dbclient && put dropbear_dropbearkey dropbearkey )
( cpsrc cmark-0.31.1 cmark; mkdir b; cd b; cmake .. -DCMAKE_C_COMPILER="$CC" -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=$ARCH -DCMAKE_BUILD_TYPE=None -DCMAKE_C_FLAGS="$CF" -DBUILD_SHARED_LIBS=OFF -DBUILD_TESTING=OFF >$LOG/cmark 2>&1 && make -j8 cmark_exe >>$LOG/cmark 2>&1; f=$(find . -type f -name cmark -perm -u+x | head -1); [ -n "$f" ] && put cmark_cmark $f )
( cpsrc libdeflate-1.22 libdeflate; mkdir b; cd b; cmake .. -DCMAKE_C_COMPILER="$CC" -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=$ARCH -DCMAKE_BUILD_TYPE=None -DCMAKE_C_FLAGS="$CF" -DLIBDEFLATE_BUILD_SHARED_LIB=OFF -DLIBDEFLATE_USE_SHARED_LIB=OFF >$LOG/libdeflate 2>&1 && make -j8 >>$LOG/libdeflate 2>&1; f=$(find . -type f -name libdeflate-gzip -perm -u+x | head -1); [ -n "$f" ] && put libdeflate_gzip $f )
( cpsrc jimtcl-0.83 jim; CC="$CC" CC_FOR_BUILD=cc ./configure --host=$HOST --build=x86_64-linux-gnu --disable-docs --without-ext=sqlite3,readline,ssl,zlib --minimal >$LOG/jim 2>&1; make -j8 jimsh >>$LOG/jim 2>&1 || CC="$CC" CFLAGS="$CF" make -j8 jimsh >>$LOG/jim 2>&1; [ -x jimsh ] && put jimtcl_jimsh jimsh )
echo "DONE $ARCH $OPT"
