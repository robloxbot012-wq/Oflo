using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace LocalAideMonitor.Services;

/// <summary>
/// Zero-subprocess Windows PDH GPU Engine utilization sampler matching Windows Task Manager.
/// Essential on Windows WDDM Blackwell/RTX GPUs where <c>nvidia-smi --query-gpu=utilization.gpu</c>
/// can stall on the 3D ring (e.g. 6%) while CUDA/Compute engines are running at 99-100%.
/// </summary>
public static class WindowsGpuEngineMonitor
{
    private const uint PDH_FMT_DOUBLE = 0x00000200;
    private const uint PDH_MORE_DATA = 0x800007D2;
    private const uint PDH_CSTATUS_VALID_DATA = 0x00000000;
    private const uint PDH_CSTATUS_NEW_DATA = 0x00000001;

    private static readonly object Sync = new();
    private static IntPtr _query = IntPtr.Zero;
    private static IntPtr _counter = IntPtr.Zero;
    private static bool _primed;
    private static bool _failedInit;
    private static DateTime _lastSampleUtc = DateTime.MinValue;
    private static int _lastUtilPct = -1;

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct PDH_FMT_COUNTERVALUE
    {
        public uint CStatus;
        public double DoubleValue;
    }

    [StructLayout(LayoutKind.Sequential, CharSet = CharSet.Unicode)]
    private struct PDH_FMT_COUNTERVALUE_ITEM_W
    {
        public IntPtr SzName;
        public PDH_FMT_COUNTERVALUE FmtValue;
    }

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern uint PdhOpenQueryW(string? szDataSource, IntPtr dwUserData, out IntPtr phQuery);

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern uint PdhAddEnglishCounterW(IntPtr hQuery, string szFullCounterPath, IntPtr dwUserData, out IntPtr phCounter);

    [DllImport("pdh.dll")]
    private static extern uint PdhCollectQueryData(IntPtr hQuery);

    [DllImport("pdh.dll", CharSet = CharSet.Unicode)]
    private static extern uint PdhGetFormattedCounterArrayW(
        IntPtr hCounter,
        uint dwFormat,
        ref uint lpdwBufferSize,
        ref uint lpdwItemCount,
        IntPtr itemBuffer);

    [DllImport("pdh.dll")]
    private static extern uint PdhCloseQuery(IntPtr hQuery);

    /// <summary>
    /// Samples the maximum active GPU engine utilization (0-100%) across 3D, Compute, CUDA, and Copy engines,
    /// summed per (LUID, engine) across all processes exactly like Windows Task Manager.
    /// Returns -1 if PDH counters are unavailable or not yet primed.
    /// </summary>
    public static int SampleMaxEngineUtilizationPct()
    {
        if (!OperatingSystem.IsWindows()) return -1;

        lock (Sync)
        {
            if (_failedInit) return -1;

            var now = DateTime.UtcNow;
            if (_primed && _lastUtilPct >= 0 && (now - _lastSampleUtc).TotalMilliseconds < 450)
                return _lastUtilPct;

            try
            {
                if (_query == IntPtr.Zero)
                {
                    if (PdhOpenQueryW(null, IntPtr.Zero, out _query) != 0)
                    {
                        _failedInit = true;
                        return -1;
                    }
                    if (PdhAddEnglishCounterW(_query, @"\GPU Engine(*)\Utilization Percentage", IntPtr.Zero, out _counter) != 0)
                    {
                        PdhCloseQuery(_query);
                        _query = IntPtr.Zero;
                        _failedInit = true;
                        return -1;
                    }
                    // First collect primes the delta baseline; next call (~1s later) returns live rate.
                    PdhCollectQueryData(_query);
                    _primed = true;
                    _lastSampleUtc = now;
                    return -1;
                }

                if (PdhCollectQueryData(_query) != 0)
                    return _lastUtilPct;

                uint bufferSize = 0;
                uint itemCount = 0;
                uint status = PdhGetFormattedCounterArrayW(_counter, PDH_FMT_DOUBLE, ref bufferSize, ref itemCount, IntPtr.Zero);
                if (status != PDH_MORE_DATA || bufferSize == 0 || itemCount == 0)
                {
                    _lastSampleUtc = now;
                    return _lastUtilPct;
                }

                // Retry once if new GPU engine instances spawn between size probe and read (PDH_MORE_DATA).
                for (int attempt = 0; attempt < 2; attempt++)
                {
                    IntPtr buffer = Marshal.AllocHGlobal((int)bufferSize);
                    try
                    {
                        status = PdhGetFormattedCounterArrayW(_counter, PDH_FMT_DOUBLE, ref bufferSize, ref itemCount, buffer);
                        if (status == PDH_MORE_DATA && attempt == 0 && bufferSize > 0)
                            continue;
                        if (status != 0)
                            return _lastUtilPct;

                        int itemSize = Marshal.SizeOf<PDH_FMT_COUNTERVALUE_ITEM_W>();
                        var samples = new List<(string InstanceName, double Value)>((int)itemCount);
                        for (int i = 0; i < itemCount; i++)
                        {
                            IntPtr ptr = IntPtr.Add(buffer, i * itemSize);
                            var item = Marshal.PtrToStructure<PDH_FMT_COUNTERVALUE_ITEM_W>(ptr);
                            if (item.FmtValue.CStatus != PDH_CSTATUS_VALID_DATA && item.FmtValue.CStatus != PDH_CSTATUS_NEW_DATA)
                                continue;
                            double val = item.FmtValue.DoubleValue;
                            if (double.IsNaN(val) || double.IsInfinity(val) || val <= 0.01)
                                continue;
                            string name = item.SzName != IntPtr.Zero ? (Marshal.PtrToStringUni(item.SzName) ?? "") : "";
                            if (!string.IsNullOrEmpty(name))
                                samples.Add((name, val));
                        }

                        int pct = AggregateEngineUtilizationPct(samples);
                        _lastUtilPct = pct;
                        _lastSampleUtc = now;
                        return pct;
                    }
                    finally
                    {
                        Marshal.FreeHGlobal(buffer);
                    }
                }
                return _lastUtilPct;
            }
            catch
            {
                return _lastUtilPct;
            }
        }
    }

    /// <summary>
    /// Pure deterministic aggregator matching Windows Task Manager GPU Engine utilization:
    /// sums per-PID values for each (LUID, eng, engtype) bucket and returns the max across
    /// 3D, Compute, CUDA, and Copy engines (clamped 0-100%).
    /// </summary>
    public static int AggregateEngineUtilizationPct(IEnumerable<(string InstanceName, double Value)> samples)
    {
        var bucketSums = new Dictionary<string, double>(StringComparer.OrdinalIgnoreCase);

        foreach (var (rawName, val) in samples)
        {
            if (string.IsNullOrWhiteSpace(rawName) || val <= 0.0 || double.IsNaN(val) || double.IsInfinity(val))
                continue;

            int engTypeIdx = rawName.IndexOf("_engtype_", StringComparison.OrdinalIgnoreCase);
            if (engTypeIdx < 0) continue;

            string engType = rawName[(engTypeIdx + "_engtype_".Length)..].Trim();
            if (!IsComputeOrGraphicsEngine(engType))
                continue;

            // Strip leading pid_12345_ so all processes running on the same (luid, phys, eng, engtype) sum together
            int luidIdx = rawName.IndexOf("luid_", StringComparison.OrdinalIgnoreCase);
            string bucketKey = luidIdx >= 0 ? rawName[luidIdx..] : engType;

            bucketSums[bucketKey] = bucketSums.TryGetValue(bucketKey, out double prev) ? prev + val : val;
        }

        double maxPct = 0.0;
        foreach (double sum in bucketSums.Values)
        {
            if (sum > maxPct) maxPct = sum;
        }

        return Math.Clamp((int)Math.Round(maxPct), 0, 100);
    }

    private static bool IsComputeOrGraphicsEngine(string engType)
    {
        if (string.IsNullOrWhiteSpace(engType)) return false;
        return engType.Equals("3D", StringComparison.OrdinalIgnoreCase)
            || engType.StartsWith("Compute", StringComparison.OrdinalIgnoreCase)
            || engType.StartsWith("Cuda", StringComparison.OrdinalIgnoreCase)
            || engType.StartsWith("Copy", StringComparison.OrdinalIgnoreCase)
            || engType.StartsWith("HighPriority", StringComparison.OrdinalIgnoreCase)
            || engType.StartsWith("Graphics", StringComparison.OrdinalIgnoreCase);
    }
}
