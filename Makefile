CC      = mpicc
CFLAGS  = -O3 -Wall -Wextra -std=c11
LDLIBS  = -lm
SRC     = csrc/naive.c csrc/recursive_doubling.c csrc/ring.c
NP     ?= 4

all: build/test_allreduce build/bench_allreduce build/pingpong build/libringreduce.so

build:
	mkdir -p build

build/test_allreduce: tests/test_allreduce.c $(SRC) csrc/allreduce.h | build
	$(CC) $(CFLAGS) -o $@ tests/test_allreduce.c $(SRC) $(LDLIBS)

build/bench_allreduce: bench/bench_allreduce.c $(SRC) csrc/allreduce.h | build
	$(CC) $(CFLAGS) -o $@ bench/bench_allreduce.c $(SRC) $(LDLIBS)

build/pingpong: bench/pingpong.c | build
	$(CC) $(CFLAGS) -o $@ bench/pingpong.c

# Shared library for the Python trainer (ctypes)
build/libringreduce.so: $(SRC) csrc/capi.c csrc/allreduce.h | build
	$(CC) $(CFLAGS) -fPIC -shared -o $@ $(SRC) csrc/capi.c

lib: build/libringreduce.so

test: build/test_allreduce
	mpirun -np $(NP) ./build/test_allreduce

bench: build/bench_allreduce
	mpirun -np $(NP) ./build/bench_allreduce

clean:
	rm -rf build

.PHONY: all test bench clean lib

# ---- GPU (needs nvcc + NCCL; see README "GPU build") ----
NVCC      ?= nvcc
NCCL_HOME ?=
NCCL_FLAGS = $(if $(NCCL_HOME),-I$(NCCL_HOME)/include -L$(NCCL_HOME)/lib -Xlinker -rpath=$(NCCL_HOME)/lib)
NCCL_LIB  ?= -lnccl

gpu: build/bench_gpu

build/bench_gpu: gpu/bench_gpu.cu | build
	$(NVCC) -O3 -ccbin mpicxx $(NCCL_FLAGS) -o $@ $< $(NCCL_LIB)

.PHONY: gpu
