#ifndef THEIA_GI_RESERVOIR_SLANG
#define THEIA_GI_RESERVOIR_SLANG

/// Exact 48-byte ReSTIR DI storage. Field ORDER moves the second float3 past
/// the scalar group, removing alignment padding without narrowing any field.
/// Reflected offsets: samplePoint 0, W 12, w_sum 16, M 20, candidateHash 24,
/// lightIdx 28, sampleNormal 32; total 48 B, 16 B aligned.
struct Reservoir {
    float3 samplePoint;    // world-space point on the chosen light
    float  W;              // unbiased contribution weight = w_sum / (M * p_hat(y))
    float  w_sum;          // running sum of resampling weights
    uint   M;              // number of candidates this reservoir has seen
    uint   candidateHash;  // GI2.5: hash of the initial candidate (duplication map)
    uint   lightIdx;       // emissive-triangle index; 0xFFFFFFFF = empty, 0xFFFFFFFE = env
    float3 sampleNormal;   // light surface normal at samplePoint
};

static const uint kReservoirEmpty = 0xFFFFFFFFu;
static const uint kReservoirEnv   = 0xFFFFFFFEu;

#endif // THEIA_GI_RESERVOIR_SLANG
