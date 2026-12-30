all: rust nano
rust:
	cargo build --release --offline
compare: all
	python3 compare.py
.PHONY: rust compare all
CFLAGS ?= -std=c11 -Wall -O3 -march=native
nano: nano.c
	$(CC) $(CFLAGS) nano.c -lm -o nano
check: rust
	python3 test.py --bench
demo: rust
	ffmpeg -loglevel error -f lavfi -i flite=text=yes:voice=slt -ar 16000 -f s16le - | ./target/release/nanoasr demo.bin
.PHONY: check demo
