#!/bin/bash
cd "$(dirname "$0")"
nvcc -O3 -arch=sm_120 -shared -Xcompiler /MD "$@" psb_gpu.cu -o psb_gpu.dll
