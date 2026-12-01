// Source-only preparation: persistent selected upstream RTNeural float evaluator.
// This translation unit has no executable entry point or implicit forward calls.
#include "native_walk_abi.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "RTNeural/RTNeural.h"

#if !defined(RTNEURAL_USE_EIGEN) || !RTNEURAL_USE_EIGEN
#error "The selected native walking reference requires the Eigen backend."
#endif
#if defined(RTNEURAL_USE_XSIMD) && RTNEURAL_USE_XSIMD
#error "Do not enable both Eigen and xsimd."
#endif
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ != 0)
#error "Compiler fast-math would invalidate finite-value checks and the selected reference."
#endif

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "The walking ABI requires IEEE-754 binary32.");
static_assert(EIGEN_WORLD_VERSION == 3 && EIGEN_MAJOR_VERSION == 4 && EIGEN_MINOR_VERSION == 90,
              "Use the pinned Eigen 3.4.90 source tree.");
static_assert(RTNEURAL_DEFAULT_ALIGNMENT == 16,
              "The selected native comparator used 16-byte alignment.");
static_assert(!Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic>::IsRowMajor,
              "The selected reference uses column-major Dense weights.");

namespace {
using Json = nlohmann::json;
using AlignedFloats = std::vector<float, Eigen::aligned_allocator<float>>;
constexpr uint32_t kAbiVersion = 1;
constexpr size_t kInputSize = 720;
constexpr size_t kOutputSize = 12;
constexpr size_t kMaxJsonBytes = 64 * 1024 * 1024;
constexpr std::array<int, 6> kDimensions = {720, 1024, 512, 512, 512, 12};

struct Entry {
    explicit Entry(std::unique_ptr<RTNeural::Model<float>> value)
        : model(std::move(value)), input(kInputSize, 0.0f) {}
    std::unique_ptr<RTNeural::Model<float>> model;
    AlignedFloats input;
    uint64_t started = 0;
    uint64_t completed = 0;
    bool poisoned = false;
};

struct Registry {
    std::mutex mutex;
    std::unordered_map<uint64_t, std::unique_ptr<Entry>> entries;
    uint64_t next_token = 1;
    bool exhausted = false;
};

Registry& registry() {
    // Initialization and every registry use occur inside an ABI exception guard.
    static Registry value;
    return value;
}

void error_text(char* buffer, size_t capacity, const char* message) noexcept {
    if (!buffer || capacity == 0) return;
    size_t length = 0;
    while (length + 1 < capacity && message[length] != '\0') ++length;
    if (length != 0) std::memcpy(buffer, message, length);
    buffer[length] = '\0';
}

int fail(int code, char* error, size_t capacity, const char* message) noexcept {
    error_text(error, capacity, message);
    return code;
}

bool valid_error_buffer(char* error, size_t capacity) noexcept {
    return error != nullptr || capacity == 0;
}

bool is_shape(const Json& shape, int width) {
    return shape.is_array() && shape.size() == 2 && shape.at(0).is_null()
        && shape.at(1).is_number_integer() && shape.at(1) == width;
}

void require_finite_float(const Json& number) {
    if (!number.is_number()) throw std::invalid_argument("policy weight/bias must be a JSON number");
    const double wide = number.get<double>();
    if (!std::isfinite(wide) || std::abs(wide) > std::numeric_limits<float>::max()
        || !std::isfinite(number.get<float>())) {
        throw std::invalid_argument("policy weight/bias is not finite after float32 conversion");
    }
}

void validate_policy(const Json& policy) {
    if (!policy.is_object() || !is_shape(policy.at("in_shape"), static_cast<int>(kInputSize))) {
        throw std::invalid_argument("policy in_shape must be [null,720]");
    }
    const Json& layers = policy.at("layers");
    if (!layers.is_array() || layers.size() != 5) {
        throw std::invalid_argument("policy must contain exactly five Dense layers");
    }
    for (size_t index = 0; index < layers.size(); ++index) {
        const Json& layer = layers.at(index);
        if (!layer.is_object() || layer.at("type") != "dense"
            || layer.at("activation") != (index == 4 ? "tanh" : "elu")
            || !is_shape(layer.at("shape"), kDimensions[index + 1])) {
            throw std::invalid_argument("unexpected policy Dense type, activation, or shape");
        }
        const Json& weights = layer.at("weights");
        if (!weights.is_array() || weights.size() != 2) {
            throw std::invalid_argument("Dense weights must contain exactly kernel and bias arrays");
        }
        const Json& kernel = weights.at(0);
        const Json& bias = weights.at(1);
        if (!kernel.is_array() || kernel.size() != static_cast<size_t>(kDimensions[index])
            || !bias.is_array() || bias.size() != static_cast<size_t>(kDimensions[index + 1])) {
            throw std::invalid_argument("Dense input width or bias length mismatch");
        }
        // JSON stores kernels [input][output]; the RTNeural loader transposes them.
        for (const Json& row : kernel) {
            if (!row.is_array() || row.size() != static_cast<size_t>(kDimensions[index + 1])) {
                throw std::invalid_argument("Dense output width mismatch");
            }
            for (const Json& value : row) require_finite_float(value);
        }
        for (const Json& value : bias) require_finite_float(value);
    }
}

void validate_model(const RTNeural::Model<float>& model) {
    if (model.layers.size() != 10) throw std::runtime_error("parser returned an unexpected runtime layer count");
    for (size_t index = 0; index < 5; ++index) {
        const auto* dense = model.layers[index * 2];
        const auto* activation = model.layers[index * 2 + 1];
        if (!dense || !activation || dense->getName() != "dense"
            || dense->in_size != kDimensions[index] || dense->out_size != kDimensions[index + 1]
            || activation->getName() != (index == 4 ? "tanh" : "elu")
            || activation->in_size != kDimensions[index + 1] || activation->out_size != kDimensions[index + 1]) {
            throw std::runtime_error("parser returned an unexpected runtime Dense/activation layer");
        }
    }
}

#define WALK_STRINGIFY_IMPL(value) #value
#define WALK_STRINGIFY(value) WALK_STRINGIFY_IMPL(value)
#define WALK_RECORD_MACRO(name) record_macro(result, #name, WALK_STRINGIFY(name))

void record_macro(Json& result, const char* name, const char* expansion) {
    const bool defined = std::string(name) != expansion;
    result[name] = {{"defined", defined}, {"expansion", defined ? Json(expansion) : Json(nullptr)}};
}

Json build_macros() {
    Json result = Json::object();
    WALK_RECORD_MACRO(RTNEURAL_USE_EIGEN);
    WALK_RECORD_MACRO(RTNEURAL_USE_XSIMD);
    WALK_RECORD_MACRO(RTNEURAL_DEFAULT_ALIGNMENT);
    WALK_RECORD_MACRO(RTNEURAL_NO_DEBUG);
    WALK_RECORD_MACRO(EIGEN_WORLD_VERSION);
    WALK_RECORD_MACRO(EIGEN_MAJOR_VERSION);
    WALK_RECORD_MACRO(EIGEN_MINOR_VERSION);
    WALK_RECORD_MACRO(EIGEN_FAST_MATH);
    WALK_RECORD_MACRO(EIGEN_DEFAULT_TO_ROW_MAJOR);
    WALK_RECORD_MACRO(EIGEN_USE_BLAS);
    WALK_RECORD_MACRO(EIGEN_USE_MKL);
    WALK_RECORD_MACRO(EIGEN_USE_MKL_ALL);
    WALK_RECORD_MACRO(EIGEN_DONT_VECTORIZE);
    WALK_RECORD_MACRO(EIGEN_VECTORIZE);
    WALK_RECORD_MACRO(EIGEN_VECTORIZE_NEON);
    WALK_RECORD_MACRO(EIGEN_VECTORIZE_SVE);
    WALK_RECORD_MACRO(EIGEN_VECTORIZE_FMA);
    WALK_RECORD_MACRO(EIGEN_VECTORIZE_SSE);
    WALK_RECORD_MACRO(EIGEN_VECTORIZE_AVX);
    WALK_RECORD_MACRO(EIGEN_VECTORIZE_AVX2);
    WALK_RECORD_MACRO(EIGEN_ARM64_USE_SVE);
    WALK_RECORD_MACRO(EIGEN_DONT_ALIGN);
    WALK_RECORD_MACRO(EIGEN_DONT_ALIGN_STATICALLY);
    WALK_RECORD_MACRO(EIGEN_MAX_ALIGN_BYTES);
    WALK_RECORD_MACRO(EIGEN_MAX_STATIC_ALIGN_BYTES);
    WALK_RECORD_MACRO(EIGEN_IDEAL_MAX_ALIGN_BYTES);
    WALK_RECORD_MACRO(EIGEN_UNALIGNED_VECTORIZE);
    WALK_RECORD_MACRO(EIGEN_HAS_SINGLE_INSTRUCTION_MADD);
    WALK_RECORD_MACRO(__ARM_NEON);
    WALK_RECORD_MACRO(__ARM_NEON__);
    WALK_RECORD_MACRO(__ARM_FEATURE_FMA);
    WALK_RECORD_MACRO(__aarch64__);
    WALK_RECORD_MACRO(__arm64__);
    WALK_RECORD_MACRO(__APPLE__);
    WALK_RECORD_MACRO(__FAST_MATH__);
    WALK_RECORD_MACRO(__FINITE_MATH_ONLY__);
    WALK_RECORD_MACRO(FP_FAST_FMAF);
    WALK_RECORD_MACRO(__FP_FAST_FMAF);
    WALK_RECORD_MACRO(__OPTIMIZE__);
    WALK_RECORD_MACRO(NDEBUG);
    WALK_RECORD_MACRO(_OPENMP);
    WALK_RECORD_MACRO(__clang__);
    WALK_RECORD_MACRO(__clang_version__);
    WALK_RECORD_MACRO(__apple_build_version__);
    WALK_RECORD_MACRO(__GNUC__);
    WALK_RECORD_MACRO(__GNUC_MINOR__);
    WALK_RECORD_MACRO(__VERSION__);
    WALK_RECORD_MACRO(__cplusplus);
    return result;
}

Json metadata_document() {
    return {
        {"abi_version", kAbiVersion}, {"backend", "eigen"}, {"model", "RTNeural dynamic Model<float>"},
        {"input_size", kInputSize}, {"output_size", kOutputSize}, {"scalar", "float32"},
        {"rtneural_tree", "a6bc18b10ffbcbe43229f24859ec10163ef432da"},
        {"eigen_tree", "bdda52e308f4a83c6247d8ea836d8696ab693a89"},
        {"input_absolute_bound", 100.0}, {"output_absolute_bound", 1.0},
        {"eigen_version", {EIGEN_WORLD_VERSION, EIGEN_MAJOR_VERSION, EIGEN_MINOR_VERSION}},
        {"eigen_float_packet_size", Eigen::internal::packet_traits<float>::size},
        {"alignment_bytes", RTNEURAL_DEFAULT_ALIGNMENT},
        {"eigen_default_matrix_is_row_major", bool(Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic>::IsRowMajor)},
        {"parser", "parseJson<float>(validated JSON document, true)"},
        {"policy_sha256_required_by_python", "647f45d4020a4890014063ca71515231a7bd2477d9aff927571b521fc39a5833"},
        {"selected_source", {
            {"repository", "https://github.com/Nate711/pupperv3-monorepo"},
            {"monorepo_commit", "6f96c5e79faa05492992c19918f8cd90b9243281"},
            {"rtneural_tree", "a6bc18b10ffbcbe43229f24859ec10163ef432da"},
            {"eigen_tree", "bdda52e308f4a83c6247d8ea836d8696ab693a89"},
            {"json_tree", "54e02ed4712a5c990555bbb89a918daec18f6cb4"},
            {"verification", "The external frozen build manifest verifies these selected source identities."}
        }},
        {"scope", "Selected host arithmetic reference; no deployed robot equivalence or walking qualification."},
        {"handle_semantics", "monotonic process-local token; no token reuse; serialized forward/destroy; native errors poison"},
        {"metadata_runs_inference", false}, {"macros", build_macros()}
    };
}
} // namespace

extern "C" uint32_t walk_native_abi_version(void) noexcept {
    return kAbiVersion;
}

extern "C" int walk_native_create(const char* json, size_t bytes, uint64_t* out_handle,
                                  char* err, size_t err_cap) noexcept {
    error_text(err, err_cap, "");
    if (out_handle) *out_handle = 0;
    if (!valid_error_buffer(err, err_cap) || !json || !out_handle || bytes == 0 || bytes > kMaxJsonBytes) {
        return fail(WALK_NATIVE_INVALID_ARGUMENT, err, err_cap, "invalid JSON byte range, handle output, or error buffer");
    }
    try {
        Json document = Json::parse(json, json + bytes);
        validate_policy(document);
        auto model = RTNeural::json_parser::parseJson<float>(document, true);
        if (!model) return fail(WALK_NATIVE_MODEL_ERROR, err, err_cap, "RTNeural parser returned no model");
        validate_model(*model);
        auto entry = std::make_unique<Entry>(std::move(model));
        if (reinterpret_cast<uintptr_t>(entry->input.data()) % RTNEURAL_DEFAULT_ALIGNMENT != 0) {
            return fail(WALK_NATIVE_MODEL_ERROR, err, err_cap, "Eigen input allocation is not aligned");
        }
        Registry& state = registry();
        std::lock_guard<std::mutex> lock(state.mutex);
        if (state.exhausted) return fail(WALK_NATIVE_RESOURCE_ERROR, err, err_cap, "native handle tokens exhausted");
        const uint64_t token = state.next_token;
        const auto insertion = state.entries.emplace(token, std::move(entry));
        if (!insertion.second) return fail(WALK_NATIVE_RESOURCE_ERROR, err, err_cap, "native handle token collision");
        if (token == std::numeric_limits<uint64_t>::max()) state.exhausted = true;
        else ++state.next_token;
        *out_handle = token;
        return WALK_NATIVE_OK;
    } catch (const std::bad_alloc&) {
        return fail(WALK_NATIVE_RESOURCE_ERROR, err, err_cap, "allocation failed while creating native policy");
    } catch (const std::exception& error) {
        return fail(WALK_NATIVE_MODEL_ERROR, err, err_cap, error.what());
    } catch (...) {
        return fail(WALK_NATIVE_MODEL_ERROR, err, err_cap, "unknown exception creating native policy");
    }
}

extern "C" int walk_native_forward(uint64_t handle, const float* in, size_t in_count,
                                   float* out, size_t out_count, char* err, size_t err_cap) noexcept {
    error_text(err, err_cap, "");
    if (!valid_error_buffer(err, err_cap) || !in || !out || in_count != kInputSize || out_count != kOutputSize) {
        return fail(WALK_NATIVE_INVALID_ARGUMENT, err, err_cap, "forward requires 720 input floats and 12 output floats");
    }
    try {
        Registry& state = registry();
        std::lock_guard<std::mutex> lock(state.mutex);
        const auto found = state.entries.find(handle);
        if (handle == 0 || found == state.entries.end()) {
            return fail(WALK_NATIVE_INVALID_HANDLE, err, err_cap, "unknown or destroyed native handle");
        }
        Entry& entry = *found->second;
        if (entry.poisoned) return fail(WALK_NATIVE_POISONED, err, err_cap, "native handle is poisoned");
        for (size_t index = 0; index < kInputSize; ++index) {
            const float value = in[index];
            if (!std::isfinite(value) || std::abs(value) > 100.0f) {
                return fail(WALK_NATIVE_INVALID_ARGUMENT, err, err_cap, "input must be finite with absolute value at most 100");
            }
            entry.input[index] = value;
        }
        if (entry.started == std::numeric_limits<uint64_t>::max()
            || entry.completed == std::numeric_limits<uint64_t>::max()) {
            entry.poisoned = true;
            return fail(WALK_NATIVE_RESOURCE_ERROR, err, err_cap, "native call counters exhausted");
        }
        // Any exception or invalid output after this point leaves the entry poisoned.
        entry.poisoned = true;
        ++entry.started;
        entry.model->forward(entry.input.data()); // The only model forward call site.
        ++entry.completed;
        const float* values = entry.model->getOutputs();
        std::array<float, kOutputSize> checked_output{};
        for (size_t index = 0; index < kOutputSize; ++index) {
            if (!std::isfinite(values[index]) || std::abs(values[index]) > 1.0f) {
                return fail(WALK_NATIVE_MODEL_ERROR, err, err_cap, "native output is nonfinite or outside [-1,1]; handle poisoned");
            }
            checked_output[index] = values[index];
        }
        std::copy(checked_output.begin(), checked_output.end(), out);
        entry.poisoned = false;
        return WALK_NATIVE_OK;
    } catch (const std::bad_alloc&) {
        return fail(WALK_NATIVE_RESOURCE_ERROR, err, err_cap, "allocation failed in native forward");
    } catch (const std::exception& error) {
        return fail(WALK_NATIVE_MODEL_ERROR, err, err_cap, error.what());
    } catch (...) {
        return fail(WALK_NATIVE_MODEL_ERROR, err, err_cap, "unknown native forward exception");
    }
}

extern "C" int walk_native_stats(uint64_t handle, uint64_t* started, uint64_t* completed,
                                 char* err, size_t err_cap) noexcept {
    error_text(err, err_cap, "");
    if (!valid_error_buffer(err, err_cap) || !started || !completed || started == completed) {
        return fail(WALK_NATIVE_INVALID_ARGUMENT, err, err_cap, "stats requires distinct nonnull counter outputs");
    }
    try {
        Registry& state = registry();
        std::lock_guard<std::mutex> lock(state.mutex);
        const auto found = state.entries.find(handle);
        if (handle == 0 || found == state.entries.end()) return fail(WALK_NATIVE_INVALID_HANDLE, err, err_cap, "unknown or destroyed native handle");
        *started = found->second->started;
        *completed = found->second->completed;
        return WALK_NATIVE_OK;
    } catch (const std::exception& error) {
        return fail(WALK_NATIVE_MODEL_ERROR, err, err_cap, error.what());
    } catch (...) {
        return fail(WALK_NATIVE_MODEL_ERROR, err, err_cap, "unknown native stats exception");
    }
}

extern "C" int walk_native_destroy(uint64_t handle, char* err, size_t err_cap) noexcept {
    error_text(err, err_cap, "");
    if (!valid_error_buffer(err, err_cap)) return WALK_NATIVE_INVALID_ARGUMENT;
    try {
        Registry& state = registry();
        std::lock_guard<std::mutex> lock(state.mutex);
        const auto found = state.entries.find(handle);
        if (handle == 0 || found == state.entries.end()) return fail(WALK_NATIVE_INVALID_HANDLE, err, err_cap, "unknown or already-destroyed native handle");
        state.entries.erase(found);
        return WALK_NATIVE_OK;
    } catch (const std::exception& error) {
        return fail(WALK_NATIVE_MODEL_ERROR, err, err_cap, error.what());
    } catch (...) {
        return fail(WALK_NATIVE_MODEL_ERROR, err, err_cap, "unknown native destroy exception");
    }
}

extern "C" int walk_native_metadata(char* out, size_t cap) noexcept {
    if (!out || cap == 0) return WALK_NATIVE_INVALID_ARGUMENT;
    out[0] = '\0';
    try {
        const std::string document = metadata_document().dump();
        if (document.size() >= cap) return WALK_NATIVE_BUFFER_TOO_SMALL;
        std::memcpy(out, document.c_str(), document.size() + 1);
        return WALK_NATIVE_OK;
    } catch (const std::bad_alloc&) {
        return WALK_NATIVE_RESOURCE_ERROR;
    } catch (...) {
        return WALK_NATIVE_MODEL_ERROR;
    }
}
