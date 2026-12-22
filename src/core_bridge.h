/*
 * Bridge to the ext-onnxruntime core ABI.  The text extension never links
 * against core or ORT: it resolves the versioned php_ort_get_core_api_v1 entry
 * at runtime through the same three-tier search a satellite module uses,
 * caches the immutable table, and degrades to a clear unavailable state when
 * core is absent.  Handles are opaque; allocation/free stay on the core side.
 */

#ifndef PHP_ORT_TEXT_CORE_BRIDGE_H
#define PHP_ORT_TEXT_CORE_BRIDGE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "php.h"
#include "php_ort_core_api.h"

namespace ortt {

enum class CoreTier : int {
    Unavailable = 0,
    ModuleHandle = 1,
    GlobalDlsym = 2,
};

struct CoreOutput {
    bool valid = false;
    int32_t dtype = PHP_ORT_TENSOR_UNDEFINED;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

const php_ort_core_api_v1 *coreApi();
CoreTier coreTier();
bool coreApiValid();
std::string coreBridgeError();
void coreResetCache();

/* Resolve the PHP Session zval to a borrowed handle; valid for the call only. */
php_ort_session_t resolveSession(zval *sessionZ, std::string &error);

struct CoreInputInfo {
    bool valid = false;
    int32_t dtype = PHP_ORT_TENSOR_UNDEFINED;
    std::vector<int64_t> shape;
    std::string name;
    std::string error;
};

CoreInputInfo sessionInputInfo(zval *sessionZ, size_t index);
size_t sessionInputCount(zval *sessionZ, std::string &error);

struct CoreOutputInfo {
    bool valid = false;
    int32_t dtype = PHP_ORT_TENSOR_UNDEFINED;
    std::vector<int64_t> shape;
    std::string name;
    std::string error;
};

CoreOutputInfo sessionOutputInfo(zval *sessionZ, size_t index);
size_t sessionOutputCount(zval *sessionZ, std::string &error);

/* One input tensor descriptor for a raw-buffer `run`. `data` is borrowed for
 * the call only: the core deep-copies the payload, so the caller may release
 * its buffer once `runDescs` returns. */
struct RunInputDesc {
    const void *data = nullptr;
    size_t dataSize = 0;
    std::vector<int64_t> shape;
    int32_t dtype = PHP_ORT_TENSOR_INT64;
};

/* Result of one `run` through the raw-buffer boundary. Output payloads are
 * copied into owned `bytes`; no ABI handle or borrowed pointer survives. */
struct CoreRunResult {
    bool available = false;
    bool runOk = false;
    bool released = false;
    std::vector<CoreOutput> outputs;
    std::vector<std::string> outputNames;
    std::string error;
};

/* Resolve the Session, run one synchronous inference over `descs` in model
 * input order, read every output back (shape/dtype/bytes copied out), and
 * release the whole output set. Never returns a live handle to the caller. */
CoreRunResult runDescs(zval *sessionZ, const std::vector<RunInputDesc> &descs);

/* Ordered output names the session declares; empty with `error` on failure. */
std::vector<std::string> sessionOutputNames(zval *sessionZ, std::string &error);

/* Locate the output index whose declared name matches `want`; -1 when absent. */
int findOutputIndex(const CoreRunResult &result, const std::string &want);

}  // namespace ortt

#endif  // PHP_ORT_TEXT_CORE_BRIDGE_H
