/*
 * Single-flight object state machine (P0 contract, §7.1 of the plan):
 * Unloaded -> Loading -> Loaded -> Unloading -> Unloaded.
 *
 * One load/run/unload at a time per object; concurrent callers get a state
 * error, never an implicit queue.  The mutex guards the state and the in-flight
 * run counter so the admission check and reservation cannot race.
 */

#ifndef PHP_ORT_TEXT_STATE_MACHINE_H
#define PHP_ORT_TEXT_STATE_MACHINE_H

#include <mutex>

#include "text_error.h"

namespace ortt {

enum class ObjectState { Unloaded, Loading, Loaded, Unloading };

class StateMachine {
public:
    /* Claim Loading for one load().  Throws on a competing transition. */
    void claimLoad() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ == ObjectState::Loading) {
            throw TextError(TextErrorCode::LoadInProgress, "a load is still in progress");
        }
        if (state_ == ObjectState::Loaded) {
            throw TextError(TextErrorCode::AlreadyLoaded, "already loaded");
        }
        if (state_ == ObjectState::Unloading) {
            throw TextError(TextErrorCode::LoadInProgress, "an unload is still in progress");
        }
        state_ = ObjectState::Loading;
    }

    /* Admit one run.  Only Loaded with no in-flight run may proceed. */
    void admitRun() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ == ObjectState::Loading) {
            throw TextError(TextErrorCode::LoadInProgress, "a load is still in progress");
        }
        if (state_ != ObjectState::Loaded) {
            throw TextError(TextErrorCode::NotLoaded, "load() has not completed");
        }
        if (inFlight_ != 0) {
            throw TextError(TextErrorCode::RunInProgress, "another task is still running");
        }
        ++inFlight_;
    }

    void releaseRun() {
        std::lock_guard<std::mutex> lock(mutex_);
        --inFlight_;
    }

    /* Begin unload.  Returns false when idle (nothing to tear down). */
    bool beginUnload() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (inFlight_ != 0) {
            throw TextError(TextErrorCode::UnloadInFlight, "a task is still running");
        }
        if (state_ == ObjectState::Unloaded) {
            return false;
        }
        if (state_ == ObjectState::Loading || state_ == ObjectState::Unloading) {
            throw TextError(TextErrorCode::LoadInProgress, "a load or unload is still in progress");
        }
        state_ = ObjectState::Unloading;
        return true;
    }

    void finishLoad() {
        std::lock_guard<std::mutex> lock(mutex_);
        state_ = ObjectState::Loaded;
    }

    /* Load body failed: revert to Unloaded so the call is retryable. */
    void failLoad() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ == ObjectState::Loading) state_ = ObjectState::Unloaded;
    }

    void finishUnload() {
        std::lock_guard<std::mutex> lock(mutex_);
        state_ = ObjectState::Unloaded;
    }

    /* Unload failed after beginUnload(): restore the prior Loaded state. */
    void rollbackUnload() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (state_ == ObjectState::Unloading) state_ = ObjectState::Loaded;
    }

    bool isLoaded() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return state_ == ObjectState::Loaded;
    }

    ObjectState state() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return state_;
    }

private:
    mutable std::mutex mutex_;
    ObjectState state_ = ObjectState::Unloaded;
    int inFlight_ = 0;
};

}  // namespace ortt

#endif  // PHP_ORT_TEXT_STATE_MACHINE_H
