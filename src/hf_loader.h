#ifndef CT2N_HF_LOADER_H
#define CT2N_HF_LOADER_H

#include <cstddef>
#include <string>

namespace ct2n {

// Resolves `path` (either a Hugging Face model directory or a direct path to model.safetensors)
// into `hf_dir_out` and `sf_path_out`. Returns false if it is not a valid HF checkpoint path.
bool resolve_hf_model_path(
    const std::string &path,
    std::string &hf_dir_out,
    std::string &sf_path_out
);

// Loads a standard Hugging Face checkpoint directly into a single page-aligned anonymous mmap
// memory arena (no disk cache files written). Packs & fuses weights in parallel C++20.
// Caller owns `out_arena_ptr` and must release it with `munmap(out_arena_ptr, out_arena_size)`.
bool load_hf_model_into_memory(
    const std::string &hf_dir,
    const std::string &sf_path,
    void *&out_arena_ptr,
    size_t &out_arena_size
);

} // namespace ct2n

#endif /* CT2N_HF_LOADER_H */
