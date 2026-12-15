"""Source-reviewed fixtures for the primary standalone CUDA corpus."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Fixture:
    symbol: str
    body: str
    scope: dict
    comparisons: int
    reference: str = "independent_cpu_exact"


COMMON = r"""
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
static void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr,"%s\n",cudaGetErrorString(result));
        std::exit(2);
    }
}
template<class T> struct Buffer {
    T* p;
    explicit Buffer(int n) { check(cudaMalloc(&p,n*sizeof(T))); }
    ~Buffer() { check(cudaFree(p)); }
    void put(const T* src,int n) { check(cudaMemcpy(p,src,n*sizeof(T),cudaMemcpyHostToDevice)); }
    void get(T* dst,int n) {
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        check(cudaMemcpy(dst,p,n*sizeof(T),cudaMemcpyDeviceToHost));
    }
};
template<class T> void compare(T actual,T expected,int trial,int i) {
    if (actual != expected) {
        std::fprintf(stderr,"trial=%d index=%d expected=%.17g got=%.17g\n",
                     trial,i,double(expected),double(actual));
        std::exit(3);
    }
}
"""

VECTOR = r"""
int main() {
    using T=TYPE;
    const int sizes[]={0,1,31,32,33,131};
    constexpr int cap=139;
    T input[cap], output[cap];
    bool done[cap];
    Buffer<T> dst(cap), src(cap);
    Buffer<bool> flags(cap);
    for (int trial=0; trial<6; ++trial) {
        int n=sizes[trial], blocks=BLOCKS;
        const T val=T(trial%2 ? -7 : 5);
        for (int i=0;i<cap;++i) {
            input[i]=T((i*19+trial)%53-26);
            output[i]=T(-103);
            done[i]=trial%3==0 || (trial%3==1 && i%4==0);
        }
        src.put(input,cap);
        flags.put(done,cap);
        dst.put(INITIAL,cap);
        LAUNCH;
        dst.get(output,cap);
        for (int i=0;i<cap;++i)
            compare(output[i], i<n ? ACTIVE : INACTIVE,trial,i);
    }
}
"""


def vector(symbol, dtype, args, expected, *, grid_stride=False, inplace=False, extra=None):
    initial = "input" if inplace else "output"
    body = (VECTOR.replace("TYPE", dtype).replace("INITIAL", initial)
            .replace("BLOCKS", "2" if grid_stride else "(n+31)/32+1")
            .replace("LAUNCH", f"{symbol}{extra or ''}<<<blocks,32>>>({args})")
            .replace("INACTIVE", "input[i]" if inplace else "T(-103)").replace("ACTIVE", expected))
    return Fixture(symbol, body, {"sizes": [0, 1, 31, 32, 33, 131], "threads": 32,
                                  "blocks": [2]*6 if grid_stride else [1, 2, 2, 2, 3, 6],
                                  "dtype": dtype, "guard_elements": True, "comparison": "exact"}, 6*139)


TRANSPOSE = r"""
int main() {
    const int shapes[][4]={{1,1,1,4},{2,3,7,12},{2,2,35,8}};
    for (int trial=0;trial<3;++trial) {
        int b=shapes[trial][0],h=shapes[trial][1],l=shapes[trial][2],d=shapes[trial][3];
        int n=b*h*l*d;
        std::vector<float> input(n), output(n+8,-103), reference(output);
        for (int i=0;i<n;++i) input[i]=float(i)*0.25f-17.f;
        for (int bi=0;bi<b;++bi) for (int li=0;li<l;++li)
            for (int hi=0;hi<h;++hi) for (int di=0;di<d;++di) {
                int idx=DEST_INDEX;
                reference[idx]=input[((bi*l+li)*h+hi)*d+di];
            }
        Buffer<float> src(n), dst(n+8);
        src.put(input.data(),n);
        dst.put(output.data(),n+8);
        SYMBOL<float><<<dim3((l*d/4+31)/32,b,h),32>>>(dst.p,src.p,h,d,l);
        dst.get(output.data(),n+8);
        for (int i=0;i<n+8;++i) compare(output[i],reference[i],trial,i);
    }
}
"""


def transpose(axis):
    symbol = f"transpose_4d_batch_major_mem_{axis}_cache"
    dest = ("(((bi*h+hi)*(d/4)+di/4)*l+li)*4+di%4" if axis == "k" else
            "((bi*h+hi)*l+li)*d+di")
    shapes = [[1, 1, 1, 4], [2, 3, 7, 12], [2, 2, 35, 8]]
    return Fixture(symbol, TRANSPOSE.replace("DEST_INDEX", dest).replace("SYMBOL", symbol),
                   {"batch_heads_length_width": shapes, "threads": 32, "dtype": "float32",
                    "comparison": "exact", "guard_elements": 8}, 1652)


SUM_LENGTH = r"""
int main() {
    const int shapes[][3]={{1,0,1},{2,1,33},{3,7,65}};
    for (int trial=0;trial<3;++trial) {
        const int b=shapes[trial][0],l=shapes[trial][1],h=shapes[trial][2], n=b*h;
        std::vector<float> input(b*l*h+1), output(n+8,-103);
        for (int i=0;i<b*l*h;++i) input[i]=float((i*13)%31-15)*0.25f;
        Buffer<float> src(input.size()), dst(n+8);
        src.put(input.data(),input.size());
        dst.put(output.data(),n+8);
        sum_length_dimension<float><<<b,32>>>(dst.p,src.p,b,l,h);
        dst.get(output.data(),n+8);
        for (int i=0;i<n+8;++i) {
            double expected=i<n ? 0 : -103;
            if (i<n) for (int step=0;step<l;++step) expected+=input[(i/h*l+step)*h+i%h];
            compare(output[i],float(expected),trial,i);
        }
    }
}
"""

DEQUANT = r"""
int main() {
    const int sizes[]={0,1,33,65};
    constexpr int cap=72;
    Buffer<char4> src(cap);
    Buffer<float4> dst(cap);
    Buffer<float> scale(1);
    char4 input[cap];
    float4 output[cap];
    const float scales[]={1.f,-0.5f,0.f,0.125f};
    for (int trial=0;trial<4;++trial) {
        int n=sizes[trial];
        for (int i=0;i<cap;++i) {
            input[i]=make_char4(i-58, 30-i, (i*3)%97-43, i%23-17);
            output[i]=make_float4(-103,-103,-103,-103);
        }
        src.put(input,cap);
        scale.put(scales+trial,1);
        dst.put(output,cap);
        dequantized_kernel<<<(n+31)/32+1,32>>>(dst.p,src.p,n,scale.p);
        dst.get(output,cap);
        for (int i=0;i<cap;++i) {
            const int a[]={input[i].x,input[i].y,input[i].z,input[i].w};
            const float b[]={output[i].x,output[i].y,output[i].z,output[i].w};
            for (int j=0;j<4;++j) compare(b[j],i<n ? a[j]*scales[trial] : -103.f,trial,4*i+j);
        }
    }
}
"""

PAD_EMBEDDING = r"""
int main() {
    const int shapes[][3]={{1,1,1},{5,0,9},{33,7,9},{3,23,41}};
    for (int trial=0;trial<4;++trial) {
        int width=shapes[trial][0], rows=shapes[trial][1], capacity=shapes[trial][2];
        int n=capacity*width, live=rows*width;
        std::vector<float> input(live+1), output(n+8,-103), reference(output);
        for (int i=0;i<live;++i) input[i]=float((17*i)%41-20)*0.125f;
        for (int i=0;i<n;++i) reference[i]=i<live ? input[i] : 0.f;
        Buffer<float> src(live+1), dst(n+8);
        src.put(input.data(),live+1);
        dst.put(output.data(),n+8);
        paddingEmbeddingKernel<float><<<2,32>>>(dst.p,src.p,width,rows,capacity);
        dst.get(output.data(),n+8);
        for (int i=0;i<n+8;++i) compare(output[i],reference[i],trial,i);
    }
}
"""

# Instance IDs identify reviewed contracts; matching names alone never select a fixture.
FIXTURES = {
    "corpus-op-a640f0eba6ace1937e1e39eb": transpose("k"),
    "corpus-op-39c4f313d32d461cbca9f119": transpose("v"),
    "corpus-op-ae46e2c0bd67ace15e05a779": vector("fill_float", "float", "dst.p,val,n", "val"),
    "corpus-op-3d2c3f8383dc94aa4e0a3b7a": vector("fill_buffer", "int", "dst.p,val,n", "val"),
    "corpus-op-fcc538f588c9387ee1ffaf51": vector("copy_buffer", "int", "dst.p,src.p,n", "input[i]",
                                               grid_stride=True, extra="<int>"),
    "corpus-op-40e27a3fda2c551b1da29d8c": vector("minusUnfinishedSeqlen", "int", "dst.p,flags.p,n",
                                               "done[i] ? input[i] : input[i]-1", grid_stride=True, inplace=True),
    "corpus-op-066aa436b8aec875b348401c": vector("plusUnfinishedSeqlen", "int", "dst.p,flags.p,n",
                                               "done[i] ? input[i] : input[i]+1", grid_stride=True, inplace=True),
    "corpus-op-dac6c2d935aefcf219ebe531": vector("plusScalar", "float", "dst.p,val,n", "input[i]+val",
                                               grid_stride=True, inplace=True, extra="<float>"),
    "corpus-op-d29f77ed73a9bef901b2bd80": vector("init_shared_contexts", "int", "dst.p,n", "i"),
    "corpus-op-6494b21521e9fef32bae4f77": Fixture("sum_length_dimension", SUM_LENGTH, {
        "batch_length_hidden": [[1, 0, 1], [2, 1, 33], [3, 7, 65]], "threads": 32,
        "dtype": "float32", "comparison": "exact", "guard_elements": 8,
    }, 286),
    "corpus-op-ef0756e7660e4d136a964f6f": Fixture("dequantized_kernel", DEQUANT, {
        "sizes": [0, 1, 33, 65], "scales": [1, -0.5, 0, 0.125], "threads": 32,
        "dtype": "int8_to_float32", "comparison": "exact", "guard_elements": True,
    }, 1152),
    "corpus-op-e7e4a1377a2054c48794f2d6": Fixture("paddingEmbeddingKernel", PAD_EMBEDDING, {
        "width_rows_capacity": [[1, 1, 1], [5, 0, 9], [33, 7, 9], [3, 23, 41]],
        "blocks": 2, "threads": 32, "dtype": "float32", "comparison": "exact",
        "guard_elements": 8,
    }, 498),
}
