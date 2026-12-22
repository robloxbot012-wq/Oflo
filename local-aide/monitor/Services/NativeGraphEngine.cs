using System;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.Json;
using LocalAideMonitor.Models;
using Microsoft.Win32.SafeHandles;

namespace LocalAideMonitor.Services;

public sealed class SafeGraphHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    internal SafeGraphHandle() : base(ownsHandle: true) { }
    internal SafeGraphHandle(IntPtr ptr) : base(ownsHandle: true) => SetHandle(ptr);

    protected override bool ReleaseHandle()
    {
        NativeGraphEngine.CloseGraphRaw(handle);
        return true;
    }
}

public sealed class SafeTelemetryHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    internal SafeTelemetryHandle() : base(ownsHandle: true) { }
    internal SafeTelemetryHandle(IntPtr ptr) : base(ownsHandle: true) => SetHandle(ptr);

    protected override bool ReleaseHandle()
    {
        NativeGraphEngine.CloseTelemetryRaw(handle);
        return true;
    }
}

public sealed class NativeGraphEngine
{
    private const string DllName = "jstack_graph_engine";
    public const uint ExpectedAbiVersion = 1;

    private static readonly JsonSerializerOptions JsonOpts = new()
    {
        PropertyNameCaseInsensitive = true
    };

    private static int _resolverRegistered;
    private static readonly object _initLock = new();
    private static bool _initialized;

    public static bool IsAvailable { get; private set; }
    public static uint AbiVersion { get; private set; }
    public static string EngineVersion { get; private set; } = "";
    public static string LoadedDllPath { get; private set; } = "";
    public static string LastLoadError { get; private set; } = "";

    static NativeGraphEngine()
    {
        EnsureInitialized();
    }

    public static void EnsureInitialized()
    {
        if (_initialized) return;
        lock (_initLock)
        {
            if (_initialized) return;
            RegisterResolverOnce();
            try
            {
                uint abi = jstack_engine_abi_version();
                AbiVersion = abi;
                string verJson = ConsumeCString(jstack_engine_version());
                if (abi != ExpectedAbiVersion)
                {
                    IsAvailable = false;
                    LastLoadError = $"ABI version mismatch (expected {ExpectedAbiVersion}, got {abi}).";
                }
                else
                {
                    if (!string.IsNullOrWhiteSpace(verJson))
                    {
                        using var doc = JsonDocument.Parse(verJson);
                        if (doc.RootElement.TryGetProperty("version", out var vp))
                            EngineVersion = vp.GetString() ?? "";
                    }
                    IsAvailable = true;
                    LastLoadError = "";
                }
            }
            catch (Exception ex)
            {
                IsAvailable = false;
                LastLoadError = $"{ex.GetType().Name}: {ex.Message}";
            }
            _initialized = true;
        }
    }

    private static void RegisterResolverOnce()
    {
        if (System.Threading.Interlocked.Exchange(ref _resolverRegistered, 1) != 0)
            return;
        try
        {
            NativeLibrary.SetDllImportResolver(typeof(NativeGraphEngine).Assembly, ResolveNativeLibrary);
        }
        catch
        {
            // Already registered in test host
        }
    }

    private static IntPtr ResolveNativeLibrary(string libraryName, Assembly assembly, DllImportSearchPath? searchPath)
    {
        if (!string.Equals(libraryName, DllName, StringComparison.OrdinalIgnoreCase))
            return IntPtr.Zero;

        string fileName = $"{DllName}.dll";
        string? procDir = Path.GetDirectoryName(Environment.ProcessPath);
        string[] candidates =
        {
            Path.Combine(AppContext.BaseDirectory, fileName),
            string.IsNullOrWhiteSpace(procDir) ? "" : Path.Combine(procDir, fileName),
            Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "rust-engine", "target", "release", fileName)),
            Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "rust-engine", "target", "release", fileName)),
            Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "..", "..", "..", "..", "rust-engine", "target", "debug", fileName))
        };

        foreach (string path in candidates)
        {
            if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
                continue;
            if (NativeLibrary.TryLoad(path, out IntPtr handle))
            {
                LoadedDllPath = path;
                return handle;
            }
        }

        return IntPtr.Zero;
    }

    public static SafeGraphHandle? OpenGraph(string repoRoot)
    {
        EnsureInitialized();
        if (!IsAvailable || string.IsNullOrWhiteSpace(repoRoot)) return null;
        try
        {
            byte[] utf8 = ToNullTerminatedUtf8(repoRoot);
            IntPtr ptr = jstack_graph_open(utf8);
            return ptr == IntPtr.Zero ? null : new SafeGraphHandle(ptr);
        }
        catch (Exception ex)
        {
            LastLoadError = ex.Message;
            return null;
        }
    }

    public static GraphProjectionDto ProjectGraph(SafeGraphHandle handle, GraphProjectionRequestDto request)
    {
        if (!IsAvailable)
            return GraphProjectionDto.Empty("error", $"Rust engine unavailable: {LastLoadError}");
        if (handle == null || handle.IsInvalid || handle.IsClosed)
            return GraphProjectionDto.Empty("error", "Invalid graph handle");

        bool addedRef = false;
        try
        {
            handle.DangerousAddRef(ref addedRef);
            string reqJson = JsonSerializer.Serialize(request, JsonOpts);
            byte[] utf8 = ToNullTerminatedUtf8(reqJson);
            IntPtr resPtr = jstack_graph_sync_and_project(handle.DangerousGetHandle(), utf8);
            string json = ConsumeCString(resPtr);
            if (string.IsNullOrWhiteSpace(json))
                return GraphProjectionDto.Empty("error", "Empty response from Rust graph engine");
            var dto = JsonSerializer.Deserialize<GraphProjectionDto>(json, JsonOpts);
            return dto ?? GraphProjectionDto.Empty("error", "Failed to deserialize GraphProjectionDto");
        }
        catch (Exception ex)
        {
            return GraphProjectionDto.Empty("error", ex.Message);
        }
        finally
        {
            if (addedRef) handle.DangerousRelease();
        }
    }

    public static SafeTelemetryHandle? OpenTelemetry(NativeTelemetryConfigDto config)
    {
        EnsureInitialized();
        if (!IsAvailable || config == null) return null;
        try
        {
            string cfgJson = JsonSerializer.Serialize(config, JsonOpts);
            byte[] utf8 = ToNullTerminatedUtf8(cfgJson);
            IntPtr ptr = jstack_telemetry_open(utf8);
            return ptr == IntPtr.Zero ? null : new SafeTelemetryHandle(ptr);
        }
        catch (Exception ex)
        {
            LastLoadError = ex.Message;
            return null;
        }
    }

    public static NativeTelemetryRollupDto? PollTelemetry(SafeTelemetryHandle handle, NativeTelemetryPollRequestDto request)
    {
        if (!IsAvailable || handle == null || handle.IsInvalid || handle.IsClosed)
            return null;

        bool addedRef = false;
        try
        {
            handle.DangerousAddRef(ref addedRef);
            string reqJson = JsonSerializer.Serialize(request, JsonOpts);
            byte[] utf8 = ToNullTerminatedUtf8(reqJson);
            IntPtr resPtr = jstack_telemetry_poll(handle.DangerousGetHandle(), utf8);
            string json = ConsumeCString(resPtr);
            if (string.IsNullOrWhiteSpace(json)) return null;
            return JsonSerializer.Deserialize<NativeTelemetryRollupDto>(json, JsonOpts);
        }
        catch
        {
            return null;
        }
        finally
        {
            if (addedRef) handle.DangerousRelease();
        }
    }

    internal static void CloseGraphRaw(IntPtr handle)
    {
        if (handle == IntPtr.Zero || !IsAvailable) return;
        try { jstack_graph_close(handle); } catch { }
    }

    internal static void CloseTelemetryRaw(IntPtr handle)
    {
        if (handle == IntPtr.Zero || !IsAvailable) return;
        try { jstack_telemetry_close(handle); } catch { }
    }

    private static byte[] ToNullTerminatedUtf8(string s)
    {
        int len = Encoding.UTF8.GetByteCount(s);
        var buf = new byte[len + 1];
        Encoding.UTF8.GetBytes(s, 0, s.Length, buf, 0);
        buf[len] = 0;
        return buf;
    }

    private static string ConsumeCString(IntPtr ptr)
    {
        if (ptr == IntPtr.Zero) return "";
        try
        {
            return Marshal.PtrToStringUTF8(ptr) ?? "";
        }
        finally
        {
            jstack_free_string(ptr);
        }
    }

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    private static extern uint jstack_engine_abi_version();

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr jstack_engine_version();

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    private static extern void jstack_free_string(IntPtr ptr);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr jstack_graph_open(byte[] repoRootUtf8);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    private static extern void jstack_graph_close(IntPtr handle);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr jstack_graph_sync_and_project(IntPtr handle, byte[] requestJsonUtf8);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr jstack_telemetry_open(byte[] configJsonUtf8);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    private static extern void jstack_telemetry_close(IntPtr handle);

    [DllImport(DllName, CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr jstack_telemetry_poll(IntPtr handle, byte[] activeChatsJsonUtf8);
}
