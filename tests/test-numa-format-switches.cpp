#include "ggml-cpp.h"
#include "ggml-cpu.h"
#include "ggml-backend-impl.h"
#include <cstdio>
#include <cstdlib>
#include <initializer_list>

struct format_case {
    ggml_type type;
    const char * variable;
    bool supported;
};

int main() {
    ggml_backend_load_all();
    auto * device = ggml_backend_dev_by_name("NUMA0");
    if (!device || !ggml_cpu_has_avx2()) {
        return 77;
    }

    const format_case formats[] = {
        { GGML_TYPE_Q4_K,  "GGML_CPU_NUMA_REPACK",       true },
        { GGML_TYPE_Q3_K,  "GGML_CPU_NUMA_REPACK_Q3_K",  ggml_cpu_has_avx512() && __builtin_cpu_supports("avx512bw") },
        { GGML_TYPE_MXFP4, "GGML_CPU_NUMA_REPACK_MXFP4", true },
    };
    auto * registry = ggml_backend_dev_backend_reg(device);
    for (const auto & enabled : formats) {
        for (const auto & option : formats) {
            setenv(option.variable, option.type == enabled.type ? "1" : "0", 1);
        }
        auto create = reinterpret_cast<ggml_backend_create_matmul_weight_alias_t>(
            ggml_backend_reg_get_proc_address(registry, "ggml_backend_create_matmul_weight_alias"));
        if (!create) {
            return 1;
        }
        for (const auto & f : formats) {
            for (auto * buft : { ggml_backend_dev_buffer_type(device), ggml_backend_cpu_buffer_type() }) {
                for (int rows : { 15, 16 }) {
                    ggml_context_ptr context(ggml_init({ 4096, nullptr, true }));
                    auto * t = ggml_new_tensor_2d(context.get(), f.type, 256, rows);
                    ggml_backend_buffer_ptr allocation(ggml_backend_alloc_ctx_tensors_from_buft(context.get(), buft));
                    if (!allocation || create(t)) {
                        return 1;
                    }
                    t->flags |= GGML_TENSOR_FLAG_MATMUL_WEIGHT;
                    ggml_backend_buffer_ptr alias(create(t));
                    const bool expected = f.type == enabled.type && f.supported && rows == 16 &&
                                          buft == ggml_backend_dev_buffer_type(device);
                    if (bool(alias) != expected) {
                        fprintf(stderr, "%s switch=%s rows=%d buffer=%s expected=%d\n", ggml_type_name(f.type),
                                enabled.variable, rows, ggml_backend_buft_name(buft), expected);
                        return 1;
                    }
                }
            }
        }
    }

    for (const auto & option : formats) {
        unsetenv(option.variable);
    }
    return ggml_backend_reg_get_proc_address(registry, "ggml_backend_create_matmul_weight_alias") ? 1 : 0;
}
