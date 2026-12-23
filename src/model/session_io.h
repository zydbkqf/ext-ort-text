/*
 * Plain-C++ tensor IO between a model runner and the session that executes its
 * inference.  Carries no Zend type or ABI handle: the runner depends on the
 * `SessionExecutor` interface so a test double can supply a fixed output set
 * and record the input descriptors, without a real core session or ORT.
 */

#ifndef ORTT_SESSION_IO_H
#define ORTT_SESSION_IO_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "php_ort_core_api.h"

struct _zval_struct;
typedef struct _zval_struct zval;

namespace ortt {

struct CoreOutput {
    bool valid = false;
    int32_t dtype = PHP_ORT_TENSOR_UNDEFINED;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

/* One input tensor descriptor for a raw-buffer `run`. `data` is borrowed for
 * the call only: the core deep-copies the payload, so the caller may release
 * its buffer once `run` returns. */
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

class SessionExecutor {
public:
    virtual ~SessionExecutor() = default;
    virtual CoreRunResult run(const std::vector<RunInputDesc> &inputs) = 0;
};

/* Production adapter over a core session zval; defined in the Zend bridge unit. */
std::unique_ptr<SessionExecutor> makeBridgeExecutor(zval *sessionZ);

/* Locate the output index whose declared name matches `want`; -1 when absent. */
int findOutputIndex(const CoreRunResult &result, const std::string &want);

}  // namespace ortt

#endif  // ORTT_SESSION_IO_H
