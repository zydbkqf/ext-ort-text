/*
 * Internal capability registry (P0, §4.2).  One query entry point, but the
 * state is recorded per dimension instead of collapsed into a single
 * available/unavailable boolean, so error codes and diagnostics are not lost.
 * The public capabilities()/availableComponents() surface is deferred to P2
 * and reads the same registry.
 */

#ifndef PHP_ORT_TEXT_CAPABILITY_H
#define PHP_ORT_TEXT_CAPABILITY_H

#include <string>

namespace ortt {

enum class AssetState { Provided, Bundled, Missing, Invalid, Unverified };

/* Compile-time dimension: whether an optional component was compiled in. */
enum class BuildDimension { CompiledOut, CompiledIn };

/* core ABI / caps dimension: what the resolved core build exposes. */
enum class CoreDimension { Unknown, Available, Missing };

/* Model contract dimension: input/output names, dtype, shape, task fields. */
enum class ContractDimension { Unchecked, Matched, Mismatched };

struct CapabilitySnapshot {
    BuildDimension build = BuildDimension::CompiledIn;
    AssetState asset = AssetState::Missing;
    bool sessionLoaded = false;
    CoreDimension core = CoreDimension::Unknown;
    ContractDimension contract = ContractDimension::Unchecked;
    std::string assetDetail;
};

class CapabilityRegistry {
public:
    void setBuild(BuildDimension v) { snapshot_.build = v; }
    void setAsset(AssetState v, const std::string &detail = {}) {
        snapshot_.asset = v;
        snapshot_.assetDetail = detail;
    }
    void setSessionLoaded(bool v) { snapshot_.sessionLoaded = v; }
    void setCore(CoreDimension v) { snapshot_.core = v; }
    void setContract(ContractDimension v) { snapshot_.contract = v; }

    const CapabilitySnapshot &snapshot() const { return snapshot_; }

private:
    CapabilitySnapshot snapshot_;
};

}  // namespace ortt

#endif  // PHP_ORT_TEXT_CAPABILITY_H
