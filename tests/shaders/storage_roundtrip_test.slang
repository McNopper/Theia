// Exact DI storage-layout oracle: load every declared field of the production
// Reservoir and copy it to a second slot through the actual structured-buffer ABI.
import gi_reservoir;

[[vk::binding(0, 0)]] RWStructuredBuffer<Reservoir> records;

[shader("compute")]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x != 0u) {
        return;
    }
    uint count = 0u;
    uint stride = 0u;
    records.GetDimensions(count, stride);
    // The test buffer contains count/2 source records followed by copies.
    const uint inputs = count / 2u;
    for (uint i = 0u; i < inputs; ++i) {
        const Reservoir value = records[i];
        records[inputs + i] = value;
    }
}
