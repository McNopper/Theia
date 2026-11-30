#ifndef DEMO_RESTIRDICLI_HPP
#define DEMO_RESTIRDICLI_HPP

#include <string_view>

namespace theia {

/// Theia's direct-light ReSTIR command-line options. Temporal reuse is a
/// diagnostic switch: disabling it does not disable the direct-light reservoir.
struct RestirDiCliOptions {
    bool restirDiEnabled = true;
    bool restirDiTemporalEnabled = true;
};

/// Apply one ReSTIR DI option. Returns false for an unrelated argument so the
/// caller can continue through the remaining Theia and shared CLI options.
[[nodiscard]] inline bool applyRestirDiCliArg(std::string_view arg, RestirDiCliOptions& options) noexcept {
    if (arg == "--no-restir-di") {
        options.restirDiEnabled = false;
        return true;
    }
    if (arg == "--no-restir-di-temporal") {
        options.restirDiTemporalEnabled = false;
        return true;
    }
    return false;
}

} // namespace theia

#endif // DEMO_RESTIRDICLI_HPP
