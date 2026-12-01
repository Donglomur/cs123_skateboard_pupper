#ifndef PUPPER_NATIVE_WALK_ABI_H
#define PUPPER_NATIVE_WALK_ABI_H

#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define WALK_NATIVE_EXPORT __attribute__((visibility("default")))
#else
#define WALK_NATIVE_EXPORT
#endif
#ifdef __cplusplus
#define WALK_NATIVE_NOEXCEPT noexcept
extern "C" {
#else
#define WALK_NATIVE_NOEXCEPT
#endif

enum walk_native_result {
    WALK_NATIVE_OK = 0,
    WALK_NATIVE_INVALID_ARGUMENT = 1,
    WALK_NATIVE_INVALID_HANDLE = 2,
    WALK_NATIVE_MODEL_ERROR = 3,
    WALK_NATIVE_POISONED = 4,
    WALK_NATIVE_RESOURCE_ERROR = 5,
    WALK_NATIVE_BUFFER_TOO_SMALL = 6
};

/* Caller supplies valid memory for each buffer/count; optional err may be NULL
 * only when err_cap is zero. Error text is NUL terminated when capacity permits.
 * The Python caller must verify the exact policy SHA before loading this library.
 * ABI tokens are process-local, nonzero, never reused, and are not pointers.
 * These functions contain no actor history, control handoff, or physical state. */
WALK_NATIVE_EXPORT uint32_t walk_native_abi_version(void) WALK_NATIVE_NOEXCEPT;

/* Parses once from the supplied JSON byte range after independent schema and
 * finite-float validation. On failure, a valid out_handle is set to zero. */
WALK_NATIVE_EXPORT int walk_native_create(const char* json, size_t bytes,
                                        uint64_t* out_handle,
                                        char* err, size_t err_cap) WALK_NATIVE_NOEXCEPT;

/* Requires 720 finite floats with abs <= 100 and space for exactly 12 outputs.
 * Valid calls make one Model<float>::forward call using an aligned input copy.
 * Invalid arguments do not invoke the model. Native execution/output failure
 * permanently poisons the handle; output is copied only after full validation.
 * Registry locking serializes calls and destruction. */
WALK_NATIVE_EXPORT int walk_native_forward(uint64_t handle,
                                         const float* in, size_t in_count,
                                         float* out, size_t out_count,
                                         char* err, size_t err_cap) WALK_NATIVE_NOEXCEPT;

/* Counts actual forward starts and returns. A returned call whose outputs fail
 * validation is completed and poisoned. Stats remain readable after poisoning. */
WALK_NATIVE_EXPORT int walk_native_stats(uint64_t handle,
                                       uint64_t* started, uint64_t* completed,
                                       char* err, size_t err_cap) WALK_NATIVE_NOEXCEPT;

/* Rejects unknown, stale, zero, and already-destroyed tokens. */
WALK_NATIVE_EXPORT int walk_native_destroy(uint64_t handle,
                                         char* err, size_t err_cap) WALK_NATIVE_NOEXCEPT;

/* Returns NUL-terminated JSON without parsing a policy or running inference.
 * On insufficient capacity returns WALK_NATIVE_BUFFER_TOO_SMALL and, when
 * possible, writes an empty string; a 16384-byte buffer is ample for this ABI. */
WALK_NATIVE_EXPORT int walk_native_metadata(char* out, size_t cap) WALK_NATIVE_NOEXCEPT;

#ifdef __cplusplus
}
#endif
#endif
