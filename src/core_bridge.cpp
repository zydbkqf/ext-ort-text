#ifdef HAVE_CONFIG_H
#include "config.h"
#endif

#include "core_bridge.h"

#include <cstddef>
#include <cstring>

#include "dl_sym.h"
#include "zend_hash.h"
#include "zend_modules.h"

namespace ortt {

namespace {

constexpr const char *CORE_MODULE_NAME = "onnxruntime";
constexpr const char *CORE_ENTRY_SYMBOL = "php_ort_get_core_api_v1";

using core_entry_fn = const php_ort_core_api_v1 *(*) (void);

thread_local const php_ort_core_api_v1 *g_api = nullptr;
thread_local CoreTier g_tier = CoreTier::Unavailable;
thread_local bool g_valid = false;
thread_local bool g_resolved = false;
thread_local std::string g_invalidReason;

void *resolveEntry() {
    zend_module_entry *core = static_cast<zend_module_entry *>(
        zend_hash_str_find_ptr(&module_registry, CORE_MODULE_NAME,
                               std::strlen(CORE_MODULE_NAME)));
    if (core != nullptr && core->handle != nullptr) {
        void *sym = resolveModuleSymbol(core->handle, CORE_ENTRY_SYMBOL);
        if (sym != nullptr) {
            g_tier = CoreTier::ModuleHandle;
            return sym;
        }
    }

    void *sym = resolveGlobalSymbol(CORE_ENTRY_SYMBOL);
    if (sym != nullptr) {
        g_tier = CoreTier::GlobalDlsym;
        return sym;
    }

    g_tier = CoreTier::Unavailable;
    return nullptr;
}

bool fieldCovered(const php_ort_core_api_v1 *api, size_t offset, size_t width) {
    return api->struct_size >= static_cast<uint32_t>(offset + width);
}

bool validateApi(const php_ort_core_api_v1 *api, std::string &reason) {
    if (api->abi_version != PHP_ORT_CORE_ABI_VERSION) {
        reason = "core ABI version mismatch: extension expects ABI " +
                 std::to_string(PHP_ORT_CORE_ABI_VERSION) + ", core reports " +
                 std::to_string(api->abi_version);
        return false;
    }
    const size_t requiredTail =
        offsetof(php_ort_core_api_v1, err_release) + sizeof(api->err_release);
    if (api->struct_size < requiredTail) {
        reason = "core ABI struct is too small: core build predates required fields";
        return false;
    }
    auto required = [&](const char *name, size_t offset, auto fn) -> bool {
        if (!fieldCovered(api, offset, sizeof(fn)) || fn == nullptr) {
            reason = std::string("core ABI table missing required field: ") + name;
            return false;
        }
        return true;
    };
    return required("session_from_zval",
                     offsetof(php_ort_core_api_v1, session_from_zval),
                     api->session_from_zval) &&
           required("input_count", offsetof(php_ort_core_api_v1, input_count),
                    api->input_count) &&
           required("input_name", offsetof(php_ort_core_api_v1, input_name),
                    api->input_name) &&
           required("input_dtype", offsetof(php_ort_core_api_v1, input_dtype),
                    api->input_dtype) &&
           required("input_shape", offsetof(php_ort_core_api_v1, input_shape),
                    api->input_shape) &&
           required("output_count", offsetof(php_ort_core_api_v1, output_count),
                    api->output_count) &&
           required("output_name", offsetof(php_ort_core_api_v1, output_name),
                    api->output_name) &&
           required("output_dtype", offsetof(php_ort_core_api_v1, output_dtype),
                    api->output_dtype) &&
           required("output_shape", offsetof(php_ort_core_api_v1, output_shape),
                    api->output_shape) &&
           required("run", offsetof(php_ort_core_api_v1, run), api->run) &&
           required("tensor_shape", offsetof(php_ort_core_api_v1, tensor_shape),
                    api->tensor_shape) &&
           required("tensor_dtype", offsetof(php_ort_core_api_v1, tensor_dtype),
                    api->tensor_dtype) &&
           required("tensor_bytes", offsetof(php_ort_core_api_v1, tensor_bytes),
                    api->tensor_bytes) &&
           required("tensor_release", offsetof(php_ort_core_api_v1, tensor_release),
                    api->tensor_release) &&
           required("outputs_release", offsetof(php_ort_core_api_v1, outputs_release),
                    api->outputs_release) &&
           required("err_release", offsetof(php_ort_core_api_v1, err_release),
                    api->err_release);
}

void ensureResolved() {
    if (g_resolved && g_valid) return;
    g_api = nullptr;
    g_valid = false;
    g_tier = CoreTier::Unavailable;
    g_invalidReason.clear();

    void *sym = resolveEntry();
    if (sym == nullptr) {
        g_invalidReason = "onnxruntime core extension is not loaded or resolvable";
        g_resolved = false;
        return;
    }
    auto entry = reinterpret_cast<core_entry_fn>(sym);
    g_api = entry();
    if (g_api == nullptr) {
        g_invalidReason = "core entry returned a null API table";
        g_resolved = false;
        return;
    }
    g_valid = validateApi(g_api, g_invalidReason);
    g_resolved = g_valid;
}

}  // namespace

const php_ort_core_api_v1 *coreApi() {
    ensureResolved();
    return g_valid ? g_api : nullptr;
}

CoreTier coreTier() {
    ensureResolved();
    return g_tier;
}

bool coreApiValid() {
    ensureResolved();
    return g_valid;
}

std::string coreBridgeError() {
    ensureResolved();
    return g_invalidReason;
}

void coreResetCache() {
    g_resolved = false;
    g_api = nullptr;
    g_tier = CoreTier::Unavailable;
    g_valid = false;
    g_invalidReason.clear();
}

php_ort_session_t resolveSession(zval *sessionZ, std::string &error) {
    const php_ort_core_api_v1 *api = coreApi();
    if (api == nullptr) {
        error = g_invalidReason.empty() ? "core API unavailable" : g_invalidReason;
        return nullptr;
    }
    char *err = nullptr;
    php_ort_session_t session = api->session_from_zval(sessionZ, &err);
    if (err != nullptr) {
        error = err;
        api->err_release(err);
    }
    return session;
}

size_t sessionInputCount(zval *sessionZ, std::string &error) {
    const php_ort_core_api_v1 *api = coreApi();
    if (api == nullptr) {
        error = g_invalidReason.empty() ? "core API unavailable" : g_invalidReason;
        return 0;
    }
    char *err = nullptr;
    php_ort_session_t session = api->session_from_zval(sessionZ, &err);
    if (err != nullptr) {
        error = err;
        api->err_release(err);
        return 0;
    }
    if (session == nullptr) {
        error = "session unresolvable";
        return 0;
    }
    size_t count = api->input_count(session, &err);
    if (err != nullptr) {
        error = err;
        api->err_release(err);
    }
    return count;
}

CoreInputInfo sessionInputInfo(zval *sessionZ, size_t index) {
    CoreInputInfo res;
    const php_ort_core_api_v1 *api = coreApi();
    if (api == nullptr) {
        res.error = g_invalidReason.empty() ? "core API unavailable" : g_invalidReason;
        return res;
    }
    char *err = nullptr;
    php_ort_session_t session = api->session_from_zval(sessionZ, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }
    if (session == nullptr) {
        res.error = "session unresolvable";
        return res;
    }

    size_t count = api->input_count(session, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }
    if (index >= count) {
        res.error = "input index out of range";
        return res;
    }

    const char *name = api->input_name(session, index, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }
    res.name = name != nullptr ? name : "";

    res.dtype = api->input_dtype(session, index, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }

    size_t rank = 0;
    const int64_t *shape = api->input_shape(session, index, &rank, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }
    if (shape == nullptr || rank == 0) {
        res.error = "input tensor shape unavailable";
        return res;
    }
    res.shape.assign(shape, shape + rank);
    res.valid = true;
    return res;
}

namespace {

/* Releases the core-owned output set on scope exit, including when a C++
 * allocation inside readCoreOutput / push_back throws. */
class OutputSetGuard {
public:
    OutputSetGuard(const php_ort_core_api_v1 *api, php_ort_tensor_t *outputs,
                   size_t count)
        : api_(api), outputs_(outputs), count_(count) {}
    ~OutputSetGuard() { release(); }
    OutputSetGuard(const OutputSetGuard &) = delete;
    OutputSetGuard &operator=(const OutputSetGuard &) = delete;

    void release() {
        if (!released_ && outputs_ != nullptr) {
            api_->outputs_release(outputs_, count_);
        }
        released_ = true;
    }

private:
    const php_ort_core_api_v1 *api_;
    php_ort_tensor_t *outputs_;
    size_t count_;
    bool released_ = false;
};

/* Read one output tensor back through the three accessors; bytes are copied
 * out so the borrowed ABI pointer need not outlive the release. */
bool readCoreOutput(const php_ort_core_api_v1 *api, php_ort_tensor_t tensor,
                    CoreOutput &out, std::string &error) {
    char *shapeErr = nullptr;
    size_t rank = 0;
    const int64_t *shape = api->tensor_shape(tensor, &rank, &shapeErr);
    if (shapeErr != nullptr) {
        error = shapeErr;
        api->err_release(shapeErr);
        return false;
    }
    if (shape == nullptr || rank == 0) {
        error = "output tensor shape unavailable";
        return false;
    }

    char *dtypeErr = nullptr;
    out.dtype = api->tensor_dtype(tensor, &dtypeErr);
    if (dtypeErr != nullptr) {
        error = dtypeErr;
        api->err_release(dtypeErr);
        return false;
    }

    char *bytesErr = nullptr;
    size_t byteCount = 0;
    const void *bytes = api->tensor_bytes(tensor, &byteCount, &bytesErr);
    if (bytesErr != nullptr) {
        error = bytesErr;
        api->err_release(bytesErr);
        return false;
    }
    if (bytes == nullptr) {
        error = "output tensor bytes unavailable";
        return false;
    }

    out.shape.assign(shape, shape + rank);
    out.bytes.assign(static_cast<const uint8_t *>(bytes),
                     static_cast<const uint8_t *>(bytes) + byteCount);
    out.valid = true;
    return true;
}

}  // namespace

std::vector<std::string> sessionOutputNames(zval *sessionZ, std::string &error) {
    std::vector<std::string> names;
    const php_ort_core_api_v1 *api = coreApi();
    if (api == nullptr) {
        error = g_invalidReason.empty() ? "core API unavailable" : g_invalidReason;
        return names;
    }
    char *err = nullptr;
    php_ort_session_t session = api->session_from_zval(sessionZ, &err);
    if (err != nullptr) {
        error = err;
        api->err_release(err);
        return names;
    }
    if (session == nullptr) {
        error = "session unresolvable";
        return names;
    }
    size_t count = api->output_count(session, &err);
    if (err != nullptr) {
        error = err;
        api->err_release(err);
        return names;
    }
    names.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const char *name = api->output_name(session, i, &err);
        if (err != nullptr) {
            error = err;
            api->err_release(err);
            return {};
        }
        names.push_back(name != nullptr ? name : "");
    }
    return names;
}

namespace {

php_ort_session_t resolveSessionHandle(zval *sessionZ, const php_ort_core_api_v1 *api,
                                       std::string &error) {
    char *err = nullptr;
    php_ort_session_t session = api->session_from_zval(sessionZ, &err);
    if (err != nullptr) {
        error = err;
        api->err_release(err);
        return nullptr;
    }
    return session;
}

}  // namespace

size_t sessionOutputCount(zval *sessionZ, std::string &error) {
    const php_ort_core_api_v1 *api = coreApi();
    if (api == nullptr) {
        error = g_invalidReason.empty() ? "core API unavailable" : g_invalidReason;
        return 0;
    }
    char *err = nullptr;
    php_ort_session_t session = resolveSessionHandle(sessionZ, api, error);
    if (session == nullptr) return 0;
    size_t count = api->output_count(session, &err);
    if (err != nullptr) {
        error = err;
        api->err_release(err);
        return 0;
    }
    return count;
}

CoreOutputInfo sessionOutputInfo(zval *sessionZ, size_t index) {
    CoreOutputInfo res;
    const php_ort_core_api_v1 *api = coreApi();
    if (api == nullptr) {
        res.error = g_invalidReason.empty() ? "core API unavailable" : g_invalidReason;
        return res;
    }
    std::string error;
    php_ort_session_t session = resolveSessionHandle(sessionZ, api, error);
    if (session == nullptr) {
        res.error = error;
        return res;
    }

    char *err = nullptr;
    size_t count = api->output_count(session, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }
    if (index >= count) {
        res.error = "output index out of range";
        return res;
    }

    const char *name = api->output_name(session, index, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }
    res.name = name != nullptr ? name : "";

    res.dtype = api->output_dtype(session, index, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }

    size_t rank = 0;
    const int64_t *shape = api->output_shape(session, index, &rank, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }
    if (shape == nullptr || rank == 0) {
        res.error = "output tensor shape unavailable";
        return res;
    }
    res.shape.assign(shape, shape + rank);
    res.valid = true;
    return res;
}

CoreRunResult runDescs(zval *sessionZ, const std::vector<RunInputDesc> &descs) {    CoreRunResult res;
    const php_ort_core_api_v1 *api = coreApi();
    if (api == nullptr) {
        res.error = g_invalidReason.empty() ? "core API unavailable" : g_invalidReason;
        return res;
    }
    res.available = true;

    char *err = nullptr;
    php_ort_session_t session = api->session_from_zval(sessionZ, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        return res;
    }
    if (session == nullptr) {
        res.error = "session unresolvable";
        return res;
    }

    std::vector<php_ort_tensor_desc_t> inputs;
    inputs.reserve(descs.size());
    for (const RunInputDesc &desc : descs) {
        php_ort_tensor_desc_t raw{};
        raw.data = desc.data;
        raw.data_size = desc.dataSize;
        raw.shape = desc.shape.data();
        raw.rank = desc.shape.size();
        raw.dtype = desc.dtype;
        inputs.push_back(raw);
    }

    php_ort_tensor_t *outputs = nullptr;
    size_t outputCount = 0;
    int rc = api->run(session, inputs.data(), inputs.size(), &outputs,
                      &outputCount, &err);
    if (err != nullptr) {
        res.error = err;
        api->err_release(err);
        err = nullptr;
    }
    if (rc != PHP_ORT_OK) {
        if (outputs != nullptr) api->outputs_release(outputs, outputCount);
        res.released = true;
        return res;
    }
    if (outputs == nullptr) {
        res.error = "core returned a null output set";
        return res;
    }

    OutputSetGuard guard(api, outputs, outputCount);
    res.runOk = true;

    res.outputNames.reserve(outputCount);
    for (size_t i = 0; i < outputCount; ++i) {
        const char *name = api->output_name(session, i, &err);
        if (err != nullptr) {
            res.error = err;
            api->err_release(err);
            res.outputNames.push_back("");
            continue;
        }
        res.outputNames.push_back(name != nullptr ? name : "");
    }

    res.outputs.reserve(outputCount);
    for (size_t i = 0; i < outputCount; ++i) {
        CoreOutput output;
        std::string outErr;
        if (!readCoreOutput(api, outputs[i], output, outErr)) {
            if (res.error.empty() && !outErr.empty()) res.error = outErr;
        }
        res.outputs.push_back(std::move(output));
    }

    guard.release();
    res.released = true;
    return res;
}

namespace {

class BridgeSessionExecutor : public SessionExecutor {
public:
    explicit BridgeSessionExecutor(zval *sessionZ) : sessionZ_(sessionZ) {}
    CoreRunResult run(const std::vector<RunInputDesc> &inputs) override {
        return runDescs(sessionZ_, inputs);
    }

private:
    zval *sessionZ_ = nullptr;
};

}  // namespace

std::unique_ptr<SessionExecutor> makeBridgeExecutor(zval *sessionZ) {
    return std::unique_ptr<SessionExecutor>(new BridgeSessionExecutor(sessionZ));
}

}  // namespace ortt
