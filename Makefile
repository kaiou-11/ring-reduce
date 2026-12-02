CC      = mpicc
CFLAGS  = -O3 -Wall -Wextra -std=c11
LDLIBS  = -lm
SRC     = csrc/naive.c csrc/recursive_doubling.c csrc/ring.c
NP     ?= 4

all: build/test_allreduce build/bench_allreduce

build:
	mkdir -p build

build/test_allreduce: tests/test_allreduce.c $(SRC) csrc/allreduce.h | build
	$(CC) $(CFLAGS) -o $@ tests/test_allreduce.c $(SRC) $(LDLIBS)

build/bench_allreduce: bench/bench_allreduce.c $(SRC) csrc/allreduce.h | build
	$(CC) $(CFLAGS) -o $@ bench/bench_allreduce.c $(SRC) $(LDLIBS)

test: build/test_allreduce
	mpirun -np $(NP) ./build/test_allreduce

bench: build/bench_allreduce
	mpirun -np $(NP) ./build/bench_allreduce

clean:
	rm -rf build

.PHONY: all test bench clean
