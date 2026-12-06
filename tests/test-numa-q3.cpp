#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-cpu/repack.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <stdexcept>
#include <vector>

static void check(bool ok, const char * msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct matrix {
    int k = 512, rows = 32, experts = 4;
    std::vector<block_q3_K> blocks;
};

static matrix load(const char * file, const char * name, int rank, int axis) {
    gguf_context_ptr meta(gguf_init_from_file(file, {true,nullptr}));
    check(meta != nullptr, "invalid GGUF");
    const auto id = gguf_find_tensor(meta.get(), name);
    check(id >= 0 && gguf_get_tensor_type(meta.get(), id) == GGML_TYPE_Q3_K, "expected Q3_K matrix");
    const auto * ne = gguf_get_tensor_ne(meta.get(), id);
    check((axis==0 || axis==1) && (rank==0 || rank==1) && ne[axis]%2==0 && ne[3]==1, "invalid split");
    matrix m;
    m.k = ne[0]/(axis==0 ? 2 : 1);
    m.rows = ne[1]/(axis==1 ? 2 : 1);
    m.experts = std::min<int64_t>(ne[2],4);
    check(m.k%QK_K==0 && m.rows%16==0 && m.rows>=16, "ineligible slice");
    m.blocks.resize(size_t(m.experts)*m.rows*(m.k/QK_K));
    std::ifstream in(file, std::ios::binary);
    in.exceptions(std::ios::failbit | std::ios::badbit);
    const size_t base = gguf_get_data_offset(meta.get()) + gguf_get_tensor_offset(meta.get(),id);
    const size_t stride = ggml_row_size(GGML_TYPE_Q3_K, ne[0]);
    const size_t row = ggml_row_size(GGML_TYPE_Q3_K,m.k);
    for (int e=0;e<m.experts;++e) {
        const auto expert = m.experts==1 ? 0 : e*(ne[2]-1)/(m.experts-1);
        for (int j=0;j<m.rows;++j) {
            in.seekg(base + (expert*ne[1]+j+(axis==1 ? rank*m.rows : 0))*stride + (axis==0 ? rank*row : 0));
            in.read(reinterpret_cast<char *>(m.blocks.data())+(e*m.rows+j)*row,row);
        }
    }
    return m;
}

// Decode a canonical GGUF row without using the production codec or dot product.
static double reference(const block_q3_K * row, const block_q8_K * x, int blocks, double & magnitude) {
    double sum=0;
    magnitude=0;
    for (int b=0;b<blocks;++b) {
        const auto & w=row[b];
        for (int group=0;group<16;++group) {
            const unsigned lo=(w.scales[group%8]>>(group>=8 ? 4 : 0))&15;
            const unsigned hi=(w.scales[8+group%4]>>(2*(group/4)))&3;
            const double scale = (int(lo+16*hi)-32)*double(ggml_fp16_to_fp32(w.d))*x[b].d;
            for (int j=0;j<16;++j) {
                const int k=group*16+j;
                int q=(w.qs[(k/128)*32+k%32] >> (2*((k%128)/32)))&3;
                if ((w.hmask[k%32] & (1u<<(k/32)))==0) q-=4;
                const double term=scale*q*x[b].qs[k];
                sum+=term;
                magnitude+=std::abs(term);
            }
        }
    }
    return sum;
}

static void test(const matrix & m, const char * input_file) {
    const int nb=m.k/QK_K;
    const size_t n=m.blocks.size()*sizeof(block_q3_K);
    for (bool indexed : {false,true}) {
        if (indexed && m.experts==1) continue;
        ggml_context_ptr ctx(ggml_init({1u<<20,nullptr,true}));
        ggml_tensor * w = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q3_K,m.k,m.rows,indexed ? m.experts : 1);
        auto bytes=ggml_nbytes(w);
        check(bytes<=n,"incorrect weight length");
        const auto buft=ggml_backend_cpu_buffer_type();
        ggml_backend_buffer_ptr owner(ggml_backend_buft_alloc_buffer(buft,bytes));
        check(owner && ggml_backend_tensor_alloc(owner.get(),w,ggml_backend_buffer_get_base(owner.get()))==GGML_STATUS_SUCCESS,"allocation failed");
        w->flags |= GGML_TENSOR_FLAG_MATMUL_WEIGHT;
        ggml_backend_buffer_ptr packed(ggml_backend_cpu_repack_numa_alias(w));
        check(packed!=nullptr,"no Q3_K alias");
        w->buffer=packed.get();
        ggml_backend_buffer_init_tensor(packed.get(),w);
        ggml_backend_tensor_set(w,m.blocks.data(),0,bytes);
        std::vector<uint8_t> copy(bytes);
        ggml_backend_tensor_get(w,copy.data(),0,bytes);
        check(!memcmp(copy.data(),m.blocks.data(),bytes),"canonical round trip");
        const size_t off=ggml_row_size(GGML_TYPE_Q3_K,m.k)*(m.rows>16 ? 16 : 1)-3;
        ggml_backend_tensor_memset(w,0x93,off,11);
        memset(copy.data()+off,0x93,11);
        std::vector<uint8_t> partial(bytes);
        ggml_backend_tensor_get(w,partial.data(),0,bytes);
        check(partial==copy,"partial update");
        ggml_backend_buffer_clear(packed.get(),0x41);
        ggml_backend_tensor_get(w,copy.data(),0,bytes);
        check(std::all_of(copy.begin(),copy.end(),[](auto v){return v==0x41;}),"clear");
        ggml_backend_tensor_set(w,m.blocks.data(),0,bytes);
        for (int tokens : {1,4,17}) {
            const int choices=indexed ? 2 : 1;
            const int activations=indexed && tokens!=4 ? choices : 1;
            size_t arena=(1u<<20) + size_t(tokens)*choices*(m.k+m.rows)*16;
            ggml_context_ptr graph(ggml_init({arena,nullptr,false}));
            auto * x=ggml_new_tensor_3d(graph.get(),GGML_TYPE_F32,m.k,indexed ? activations : tokens,indexed ? tokens : 1);
            auto * ids=ggml_new_tensor_2d(graph.get(),GGML_TYPE_I32,choices,tokens);
            for (int t=0;t<tokens;++t) for (int j=0;j<choices;++j) {
                ((int32_t*)ids->data)[t*choices+j]=(t+j)%m.experts;
            }
            float * inputs=static_cast<float*>(x->data);
            std::mt19937 rng(357);
            for (int64_t j=0;j<ggml_nelements(x);++j) inputs[j]=(int(rng()%2047)-1023)*0.00023f;
            if (input_file) {
                std::ifstream f(input_file,std::ios::binary|std::ios::ate);
                const size_t size=f.tellg();
                check(f && size>=m.k*sizeof(float) && size%(m.k*sizeof(float))==0,"invalid activation fixture");
                f.seekg(0);
                const auto count=std::min<size_t>(size/sizeof(float),ggml_nelements(x));
                f.read(reinterpret_cast<char*>(inputs),count*sizeof(float));
                check(bool(f),"short activation fixture");
                for (int64_t j=count;j<ggml_nelements(x);++j) inputs[j]=inputs[j%count];
            }
            std::vector<block_q8_K> q(size_t(tokens)*activations*nb);
            for (int j=0;j<tokens*activations;++j) ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(inputs+j*m.k,q.data()+j*nb,m.k);
            // Ordinary batched matmul quantizes four rows together. Verify the
            // actual interleaved GEMM operands agree before using one FP64 oracle.
            if (!indexed) {
                std::vector<block_q8_Kx4> four(nb);
                for (int t=0;t+4<=tokens;t+=4) {
                    ggml_quantize_mat_q8_K_4x8(inputs+t*m.k,four.data(),m.k);
                    for (int b=0;b<nb;++b) for(int lane=0;lane<4;++lane) {
                        auto & v=q[(t+lane)*nb+b];
                        for(int k=0;k<QK_K;++k) check(four[b].d[lane]*four[b].qs[(k/8*4+lane)*8+k%8]==v.d*v.qs[k],"Q8_K quantizers disagree on fixture");
                    }
                }
            }
            auto * out=indexed ? ggml_mul_mat_id(graph.get(),w,x,ids) : ggml_mul_mat(graph.get(),w,x);
            auto * g=ggml_new_graph_custom(graph.get(),32,false);
            ggml_build_forward_expand(g,out);
            check(ggml_graph_compute_with_ctx(graph.get(),g,3)==GGML_STATUS_SUCCESS,"graph failed");
            const auto * y=static_cast<const float*>(out->data);
            double diff=0,plain_diff=0,norm=0;
            for (int t=0;t<tokens;++t) for(int j=0;j<choices;++j) {
                int e=indexed ? ((int32_t*)ids->data)[t*choices+j] : 0;
                for (int r=0;r<m.rows;r+=std::max(1,m.rows/64)) {
                    const auto * weight=m.blocks.data()+(size_t(e)*m.rows+r)*nb;
                    const auto * act=q.data()+(t*activations+j%activations)*nb;
                    double magnitude,ref=reference(weight,act,nb,magnitude);
                    float plain;
                    ggml_get_type_traits_cpu(GGML_TYPE_Q3_K)->vec_dot(m.k,&plain,0,weight,0,act,0,1);
                    double delta=y[(t*choices+j)*m.rows+r]-ref;
                    check(std::abs(delta)<=2e-6*magnitude+1e-8 && std::abs(plain-ref)<=2e-6*magnitude+1e-8,"identical-operand FP64 bound");
                    diff+=delta*delta;plain_diff+=(plain-ref)*(plain-ref);norm+=ref*ref;
                }
            }
            printf("indexed=%d tokens=%d plain_rel_l2=%.9g packed_rel_l2=%.9g\n",indexed,tokens,std::sqrt(plain_diff/norm),std::sqrt(diff/norm));
        }
    }
}
int main(int argc, char **argv) {
    ggml_cpu_init();
    if (!ggml_cpu_has_avx512()) return 77;
    try {
        matrix m;
        if (argc==1) {
            m.blocks.resize(m.k/QK_K*m.rows*m.experts);
            std::mt19937 rng(37);
            for(auto & b:m.blocks) {
                for(auto & v:b.qs) v=uint8_t(rng());
                for(auto & v:b.hmask) v=uint8_t(rng());
                for(auto & v:b.scales) v=uint8_t(rng());
                b.d=ggml_fp32_to_fp16(float(rng()%1024)/8192);
            }
        } else {
            check(argc==5 || argc==6,"expected GGUF name rank axis [activations]");
            m=load(argv[1],argv[2],std::stoi(argv[3]),std::stoi(argv[4]));
        }
        test(m,argc==6 ? argv[5] : nullptr);
    } catch (const std::exception & e) {
        fprintf(stderr,"%s\n",e.what());return 1;
    }
    return 0;
}
