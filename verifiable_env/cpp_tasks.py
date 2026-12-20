"""C++ / CUDA tasks: full-program stdin->stdout protocol.

Input format (cpp_dedup): first token n, then n whitespace-separated
tokens; output the de-duplicated tokens, one per line, in order.
Input format (cpp_sum_evens / cuda_vector_add): first token n, then n
integers; output a single integer.
"""
from __future__ import annotations

import random

from .tasks import TASKS, Task


def _tokens_cases(s, vocab_n, counts, kind):
    r = random.Random(s)
    cases = []
    for n in counts:
        if kind == "dedup":
            toks = [f"w{r.randint(0, vocab_n - 1)}" for _ in range(n)]
            cases.append(f"{n}\n" + " ".join(toks) + "\n")
        else:
            vals = [r.randint(-1000, 1000) for _ in range(n)]
            cases.append(f"{n}\n" + " ".join(map(str, vals)) + "\n")
    return cases


_CPP_DEDUP_STARTER = r'''
#include <bits/stdc++.h>
using namespace std;
int main(){ ios::sync_with_stdio(false); cin.tie(nullptr);
 int n; if(!(cin>>n)) return 0;
 vector<string> out;
 for(int i=0;i<n;++i){ string x; cin>>x; bool seen=false;
   for(auto &y: out) if(y==x){seen=true;break;}
   if(!seen) out.push_back(x); }
 for(auto &y: out) cout<<y<<"\n"; }
'''
_CPP_DEDUP_REF = r'''
#include <bits/stdc++.h>
using namespace std;
int main(){ ios::sync_with_stdio(false); cin.tie(nullptr);
 int n; if(!(cin>>n)) return 0; unordered_set<string> seen; seen.reserve(max(1,n*2));
 for(int i=0;i<n;++i){ string x; cin>>x; if(seen.insert(x).second) cout<<x<<"\n"; } }
'''

_CPP_SUM_STARTER = r'''
#include <bits/stdc++.h>
using namespace std;
int main(){ ios::sync_with_stdio(false); cin.tie(nullptr);
 long long n,total=0,x; if(!(cin>>n)) return 0;
 for(long long i=0;i<n;++i){cin>>x; if(x%2==0) total+=x;} cout<<total<<"\n"; }
'''
# Reference and a fast starter differ only trivially here; the task's
# value is the compile/run/verify pipeline. Target speedup is modest.
_CPP_SUM_REF = _CPP_SUM_STARTER

_CUDA_STARTER = r'''
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
__global__ void add(const int* a, const int* b, int* c, int n){
  int i = blockIdx.x*blockDim.x + threadIdx.x; if(i<n) c[i]=a[i]+b[i]; }
int main(){ int n; if(scanf("%d",&n)!=1) return 0;
 std::vector<int> a(n),b(n),c(n);
 for(int i=0;i<n;++i) scanf("%d",&a[i]);
 for(int i=0;i<n;++i) scanf("%d",&b[i]);
 int* da; int* db; int* dc;
 cudaMalloc(&da, n*sizeof(int)); cudaMalloc(&db, n*sizeof(int)); cudaMalloc(&dc, n*sizeof(int));
 cudaMemcpy(da,a.data(),n*sizeof(int),cudaMemcpyHostToDevice);
 cudaMemcpy(db,b.data(),n*sizeof(int),cudaMemcpyHostToDevice);
 add<<<(n>0?(n+255)/256:1),256>>>(da,db,dc,n); cudaDeviceSynchronize();
 cudaMemcpy(c.data(),dc,n*sizeof(int),cudaMemcpyDeviceToHost);
 for(int i=0;i<n;++i) printf("%d%c",c[i], i+1==n?'\n':' ');
 return 0; }
'''
_CUDA_REF = _CUDA_STARTER


def _two_arrays_cases(s, counts):
    r = random.Random(s); out = []
    for n in counts:
        a = [r.randint(-100, 100) for _ in range(n)]
        b = [r.randint(-100, 100) for _ in range(n)]
        out.append(f"{n}\n" + " ".join(map(str, a)) + "\n" + " ".join(map(str, b)) + "\n")
    return out


def register_cpp_tasks():
    TASKS["cpp_dedup_preserve_order"] = Task(
        id="cpp_dedup_preserve_order", title="C++ de-duplicate preserving order",
        language="cpp", entry_point="main",
        prompt=("Write a complete C++17 program: read n then n tokens from stdin, "
                "print tokens with duplicates removed (first-occurrence order), "
                "one per line."),
        starter_code=_CPP_DEDUP_STARTER, reference_code=_CPP_DEDUP_REF,
        make_correctness_cases=lambda s: _tokens_cases(s, 8, [0, 1, 5, 40, 120], "dedup"),
        make_benchmark_cases=lambda s: _tokens_cases(s, 1000, [50_000], "dedup"),
        target_speedup=5.0, benchmark_repeats=3, timeout_s=20.0)
    TASKS["cpp_sum_evens"] = Task(
        id="cpp_sum_evens", title="C++ sum of evens", language="cpp",
        entry_point="main",
        prompt="Write a complete C++17 program: read n then n integers, print the sum of evens.",
        starter_code=_CPP_SUM_STARTER, reference_code=_CPP_SUM_REF,
        make_correctness_cases=lambda s: _tokens_cases(s, 0, [0, 1, 6, 200], "sum"),
        make_benchmark_cases=lambda s: _tokens_cases(s, 0, [2_000_000], "sum"),
        target_speedup=1.5, benchmark_repeats=3, timeout_s=20.0)
    TASKS["cuda_vector_add"] = Task(
        id="cuda_vector_add", title="CUDA vector add", language="cuda",
        entry_point="main",
        prompt=("Write a complete CUDA program: read n, then 2n integers (a then b), "
                "print a+b elementwise space-separated. Requires nvcc + GPU."),
        starter_code=_CUDA_STARTER, reference_code=_CUDA_REF,
        make_correctness_cases=lambda s: _two_arrays_cases(s, [0, 1, 17, 300]),
        make_benchmark_cases=lambda s: _two_arrays_cases(s, [1_000_000]),
        target_speedup=2.0, benchmark_repeats=3, timeout_s=30.0)


register_cpp_tasks()
