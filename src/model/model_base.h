/*
 * Shared backend shell for P0 model objects.  Owns the single-flight state
 * machine, the five-dimension capability registry, and a strong reference to
 * the core Session zval (while the Text object holds it, the Session
 * stays alive; the caller releasing its own variable does not destruct it).
 *
 * The concrete run/head decoding lives in per-task backends; this base only
 * exposes the admission and reference lifecycle shared by all models.
 */

#ifndef ORTT_MODEL_BASE_H
#define ORTT_MODEL_BASE_H

#include <memory>
#include <string>
#include <string_view>

#include "capability.h"
#include "state_machine.h"
#include "model/backend_contract.h"
#include "pair_budget.h"
#include "model/pair_budget.h"
#include "php.h"

namespace ortt {

class ModelBackend {
public:
    ModelBackend() = default;
    ~ModelBackend() { clearSession(); }

    ModelBackend(const ModelBackend &) = delete;
    ModelBackend &operator=(const ModelBackend &) = delete;

    void setTask(std::string_view task) { task_ = std::string(task); }
    const std::string &task() const { return task_; }

    StateMachine &state() { return state_; }
    CapabilityRegistry &registry() { return registry_; }

    void setContract(BackendContract contract) { contract_ = std::move(contract); }
    BackendContract &contract() { return contract_; }
    const BackendContract &contract() const { return contract_; }

    /* Hold a strong reference to the core Session zval; replaces any prior one. */
    void setSession(zval *sessionZ) {
        clearSession();
        if (sessionZ != nullptr) {
            ZVAL_COPY(&sessionRef_, sessionZ);
            hasSession_ = true;
        }
    }

    bool hasSession() const { return hasSession_; }
    zval *sessionRef() { return hasSession_ ? &sessionRef_ : nullptr; }

    /* Type-erased engine for rule/dictionary objects; the model tasks keep this empty. */
    void setEngine(std::shared_ptr<void> engine) { engine_ = std::move(engine); }
    std::shared_ptr<void> engine() const { return engine_; }
    void clearEngine() { engine_.reset(); }

    /* Semantic matcher candidate references, supplied at load time. */
    void setReferences(std::vector<std::string> references) { references_ = std::move(references); }
    const std::vector<std::string> &references() const { return references_; }

    /* Semantic matcher load-time policy and provenance digests. */
    void setMatchPolicy(ortt::PairTruncationPolicy policy) { matchPolicy_ = policy; }
    ortt::PairTruncationPolicy matchPolicy() const { return matchPolicy_; }
    void setNliArtifactDigest(std::string digest) { nliDigest_ = std::move(digest); }
    const std::string &nliArtifactDigest() const { return nliDigest_; }
    void setTokenizerDigest(std::string digest) { tokenizerDigest_ = std::move(digest); }
    const std::string &tokenizerDigest() const { return tokenizerDigest_; }

    void clearSession() {
        if (hasSession_) {
            zval_ptr_dtor(&sessionRef_);
            hasSession_ = false;
        }
    }

private:
    StateMachine state_;
    CapabilityRegistry registry_;
    BackendContract contract_;
    zval sessionRef_ = {};
    bool hasSession_ = false;
    std::shared_ptr<void> engine_;
    std::vector<std::string> references_;
    std::string task_;
    ortt::PairTruncationPolicy matchPolicy_ = ortt::PairTruncationPolicy::TruncateAnswer;
    std::string nliDigest_;
    std::string tokenizerDigest_;
};

}  // namespace ortt

#endif  // ORTT_MODEL_BASE_H
