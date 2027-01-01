#include <new>
#include <string_view>
#include <utility>

#include "demo/Application.hpp"
#include "demo/RestirDiCli.hpp"
#include "harmonia/core/HostMemoryBudget.hpp"
#include "harmonia/core/Logger.hpp"

namespace {
constexpr float kDefaultDenoiserStrength = 0.45F;
constexpr float kRestirPtDenoiserStrength = 0.55F;
} // namespace

int main(int argc, char* const argv[]) {
    try {
        harmonia::core::Logger::setTag("THEIA");
        harmonia::app::App::Config config;
        config.title = "Theia \xe2\x80\x94 Real-Time Renderer";
        config.width = harmonia::app::AppConfig::kDemoWidth;
        config.height = harmonia::app::AppConfig::kDemoHeight;
        config.resizable = true;
        config.assetsDir = THEIA_ASSETS_DIR;
        config.sceneFile = "cornell_classic.scene.toml";

        bool cameraJitterEnabled = true;
        theia::RestirDiCliOptions restirDiOptions{};
        // GI2: ReSTIR PT Enhanced — unified DI+GI path reservoir (default on). Mutually
        // exclusive with ReSTIR DI (the unified reservoir absorbs the separate DI path).
        // `--no-restir-pt` falls back to the legacy ReSTIR DI direct-illumination path.
        bool restirPtEnabled = true;
        // GI2 full PT: multi-bounce path reservoir for the indirect term (default on,
        // only effective with PT). `--no-restir-pt-path` keeps PT but runs the classic
        // per-sample multi-bounce walk instead.
        bool restirPtPathEnabled = true;
        // TAA is a real-time *window* feature: it temporally reprojects fresh, non-accumulated
        // frames during camera motion. It is on by default for the interactive window but does
        // NOT run under offscreen capture, which uses progressive accumulation instead (the two
        // are mutually-exclusive temporal-integration approaches — see Application). `--taa`
        // force-enables it; `--no-taa` disables it.
        bool taaEnabled = true;
        bool taaForcedOn = false;
        theia::Application::SmsMode smsMode = theia::Application::SmsMode::Local;
        for (int i = 1; i < argc; ++i) {
            const std::string_view arg = argv[i];
            if (arg == "--sms-mode") {
                if (i + 1 >= argc) {
                    harmonia::core::Logger::error("--sms-mode requires a value: off, local or reuse");
                    return 2;
                }
                const std::string_view mode = argv[++i];
                if (mode == "off") {
                    smsMode = theia::Application::SmsMode::Off;
                } else if (mode == "local") {
                    smsMode = theia::Application::SmsMode::Local;
                } else if (mode == "reuse") {
                    smsMode = theia::Application::SmsMode::Reuse;
                } else {
                    harmonia::core::Logger::error("Unknown --sms-mode value: '{}' (expected off, local or reuse)",
                                                  mode);
                    return 2;
                }
                continue;
            }
            if (arg == "--no-camera-jitter") {
                cameraJitterEnabled = false;
                continue;
            }
            if (theia::applyRestirDiCliArg(arg, restirDiOptions)) {
                continue;
            }
            if (arg == "--no-restir-pt") {
                restirPtEnabled = false;
                continue;
            }
            if (arg == "--no-restir-pt-path") {
                restirPtPathEnabled = false;
                continue;
            }
            if (arg == "--no-taa") {
                taaEnabled = false;
                continue;
            }
            if (arg == "--taa") {
                taaEnabled = true;
                taaForcedOn = true;
                continue;
            }
            if (!harmonia::app::CliParser::applyCommonArg(config, i, argc, argv)) {
                harmonia::core::Logger::error("Unknown argument: '{}'", argv[i]);
                return 2;
            }
        }

        // Reject incompatible flag combinations rather than silently degrading the output.
        // Offscreen capture (--output) integrates over many jittered/stochastic samples via
        // progressive accumulation; layering TAA's temporal-reprojection blend on top double-
        // filters the result (blurring/ghosting). TAA and offscreen accumulation cannot both be
        // active, so an *explicit* --taa together with --output is not allowed.
        if (taaForcedOn && !config.outputFile.empty()) {
            harmonia::core::Logger::error(
                "--taa is incompatible with offscreen capture (--output): offscreen rendering uses "
                "progressive accumulation for anti-aliasing, and TAA would double-filter it. Drop "
                "--taa for offscreen capture, or omit --output for interactive TAA.");
            return 2;
        }

        // --no-postfx forces off every post-processing stage: the shared A-SVGF denoiser
        // (gated in App::applySceneStageConfig) and TAA here. It wins over --taa so the
        // interactive window shows the raw estimator result.
        if (config.noPostfx) {
            taaEnabled = false;
        }

        // The application object lives inside the try: when an allocation fails, its
        // destructor has brought the device to rest before the handler reports.
        theia::Application app;
        app.setCameraJitterEnabled(cameraJitterEnabled);
        app.setRestirDiEnabled(restirDiOptions.restirDiEnabled);
        app.setRestirDiTemporalEnabled(restirDiOptions.restirDiTemporalEnabled);
        app.setRestirPtEnabled(restirPtEnabled);
        app.setRestirPtPathEnabled(restirPtPathEnabled);
        app.setSmsMode(smsMode);
        // GI2 Phase 4: A-SVGF correlation awareness. ReSTIR PT's spatial reuse introduces
        // inter-pixel sample correlation (neighbours share reservoir samples). The à-trous
        // filter's per-pixel variance estimate (from the gradient/variance guide) under-counts
        // this shared-sample correlation, so a slightly stronger spatial filter compensates.
        // Temporal accumulation is unaffected — per-frame RNG reseeding keeps temporal paths
        // independent. Only tune the interactive-window denoiser; the parity/accumulation path
        // attenuates the denoiser to identity regardless.
        // M-aware denoising (GI2.7) is shipped: the denoiser reads the reservoirs' effective
        // sample count M via the HDR alpha channel.
        if (restirPtEnabled && config.denoiser.strength == kDefaultDenoiserStrength) {
            config.denoiser.strength = kRestirPtDenoiserStrength;
        }
        app.setTaaEnabled(taaEnabled);
        return app.run(std::move(config));
    } catch (const std::bad_alloc&) {
        // A host allocation failure is one ERROR line and exit code 2 instead of
        // std::terminate (core/HostMemoryBudget.hpp); the README lists the exit codes.
        return harmonia::core::logHostMemoryExhausted();
    }
}
