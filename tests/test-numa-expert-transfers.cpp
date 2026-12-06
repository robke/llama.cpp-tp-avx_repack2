#include "ggml-cpp.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

// Exercise the loader's public transfer path on three experts. A whole expert
// is a valid partial transfer on either split axis and crosses both devices.
static bool check_transfer(ggml_backend_dev_t device, ggml_type type, int rows) {
    ggml_context_ptr ctx(ggml_init({1u << 20, nullptr, true}));
    ggml_tensor * tensor = ggml_new_tensor_3d(ctx.get(), type, 512, rows, 3);
    tensor->flags |= GGML_TENSOR_FLAG_MATMUL_WEIGHT;
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(
        ctx.get(), ggml_backend_dev_buffer_type(device)));
    if (!buffer) {
        return false;
    }

    std::mt19937 rng(37);
    std::vector<uint8_t> expected(ggml_nbytes(tensor)), result(expected.size());
    auto random_byte = [&]() { return static_cast<uint8_t>(rng()); };
    std::generate(expected.begin(), expected.end(), random_byte);
    ggml_backend_tensor_set(tensor, expected.data(), 0, expected.size());
    ggml_backend_tensor_get(tensor, result.data(), 0, result.size());
    if (expected != result) {
        return false;
    }

    const size_t expert_bytes = tensor->nb[2];
    std::generate_n(expected.data() + expert_bytes, expert_bytes, random_byte);
    ggml_backend_tensor_set(tensor, expected.data() + expert_bytes, expert_bytes, expert_bytes);
    ggml_backend_tensor_get(tensor, result.data(), 0, result.size());
    if (expected != result) {
        return false;
    }
    ggml_backend_buffer_clear(buffer.get(), 0x62);
    ggml_backend_tensor_get(tensor, result.data(), 0, result.size());
    return std::all_of(result.begin(), result.end(), [](uint8_t v) { return v == 0x62; });
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t devices[] = { ggml_backend_dev_by_name("NUMA0"), ggml_backend_dev_by_name("NUMA1") };
    if (!devices[0] || !devices[1]) {
        return 77;
    }
    auto split = [](const ggml_tensor * t, void *) {
        ggml_backend_meta_split_state state{};
        state.axis = t->ne[1] == 32 ? GGML_BACKEND_SPLIT_AXIS_0 : GGML_BACKEND_SPLIT_AXIS_1;
        state.nr[0] = state.n_segments = 1;
        state.ne[0] = state.ne[1] = t->ne[state.axis] / 2;
        return state;
    };
    auto * device = ggml_backend_meta_device(devices, 2, split, nullptr);
    for (ggml_type type : { GGML_TYPE_Q3_K, GGML_TYPE_MXFP4 }) {
        // 30 output rows gives 15 per rank, exercising canonical shape fallback.
        for (int rows : {32, 64, 30}) {
            if (!check_transfer(device, type, rows)) {
                std::fprintf(stderr, "%s rows=%d: expert transfer mismatch\n", ggml_type_name(type), rows);
                return 1;
            }
        }
    }
    return 0;
}
