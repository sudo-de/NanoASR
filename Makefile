all: rust nano
rust:
	cargo build --release --offline
CFLAGS ?= -std=c11 -Wall -O3 -march=native
nano: target/nano
target/nano: baseline/nano.c
	mkdir -p target
	$(CC) $(CFLAGS) baseline/nano.c -lm -o target/nano
check: rust
	cargo test --release --offline
	python3 tests/test_train.py --bench
	python3 tests/test_batch.py
	python3 tests/test_commands.py
compare: all
	python3 bench/compare.py
bench: all
	python3 bench/bench.py "./target/nano models/demo.bin" "./target/release/nanoasr models/demo.bin"
demo: rust
	ffmpeg -loglevel error -f lavfi -i flite=text=yes:voice=slt -ar 16000 -f s16le - | ./target/release/nanoasr models/demo.bin
.PHONY: all rust nano check compare bench demo
