/*
 * Build-time capability report (P2).  One static declaration table drives
 * both `availableComponents()` ("what this build compiled in") and
 * `capabilities()` ("to what degree it works right now").
 *
 * The aggregation rules mirror the RN reference: a dimension is disabled if
 * any dependency unit is disabled, and its verification takes the most severe
 * unit state (failed-permanent > failed-retryable > unverified > verified).
 *
 * This module is Zend-free: it owns the declaration table, the per-component
 * state tree and the aggregation only.  The Zend array serialization lives in
 * the text extension entry point.
 */

#ifndef ORTT_CAPABILITY_REPORT_H
#define ORTT_CAPABILITY_REPORT_H

#include <optional>
#include <string>
#include <vector>

namespace ortt::capability {

enum class Availability { Enabled, Disabled };

enum class Verification {
    Unverified,
    Verified,
    FailedPermanent,
    FailedRetryable,
};

struct VerificationFailure {
    std::string code;
    std::string assetUnit;
    std::string message;
};

struct UnitState {
    std::string unit;
    std::vector<std::string> serves;
    Availability availability = Availability::Enabled;
    Verification verification = Verification::Unverified;
    std::optional<VerificationFailure> failure;
    /* Unit-level switches frozen by the asset manifest, as `name=value`. */
    std::vector<std::string> attributes;
};

struct DimensionState {
    std::string dimension;
    Availability availability = Availability::Enabled;
    Verification verification = Verification::Unverified;
    std::optional<VerificationFailure> failure;
};

struct PendingDimension {
    std::string dimension;
    std::string kind;  // unit-absent | data-undecided | not-implemented | host-supplied
    std::string reason;
};

struct LanguageState {
    std::string language;
    std::vector<UnitState> assets;
    std::vector<DimensionState> dimensions;
    std::vector<PendingDimension> pending;
    std::vector<std::string> analyzeFeatures;
    std::vector<std::string> generateFeatures;
    std::vector<std::string> paradigmFeatures;

    bool full() const;
};

struct ComponentState {
    std::string component;
    std::optional<std::string> indexRevision;
    std::vector<LanguageState> languages;

    bool full() const;
};

/* Aggregate one dimension from its dependency units.  Availability is disabled
 * when any unit is disabled; verification is the most severe unit state. */
DimensionState aggregateDimension(const std::string &dimension,
                                 const std::vector<UnitState> &units);

/* Compile-time component list, in declaration order. */
std::vector<std::string> availableComponents();

/* Full per-component / language / dimension report from the static table. */
std::vector<ComponentState> describeCapabilities();

const char *availabilityName(Availability value);
const char *verificationName(Verification value);
const char *verificationSeverityName(Verification value);

}  // namespace ortt::capability

#endif  // ORTT_CAPABILITY_REPORT_H
