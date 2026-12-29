using System;
using System.Net;
using System.Net.Http;

namespace LocalAideMonitor.Services;

/// <summary>
/// Centralized factory for LAN/loopback <see cref="HttpClient"/> instances with WPAD/system proxy
/// disabled (<c>UseProxy = false</c>) and warm 90s keep-alive connection pools.
/// </summary>
internal static class OfloHttpClients
{
    public static SocketsHttpHandler CreateLanHandler(
        TimeSpan? connectTimeout = null,
        TimeSpan? pooledLifetime = null,
        TimeSpan? pooledIdleTimeout = null)
    {
        return new SocketsHttpHandler
        {
            UseProxy = false,
            AutomaticDecompression = DecompressionMethods.None,
            ConnectTimeout = connectTimeout ?? TimeSpan.FromSeconds(2),
            PooledConnectionLifetime = pooledLifetime ?? TimeSpan.FromMinutes(2),
            PooledConnectionIdleTimeout = pooledIdleTimeout ?? TimeSpan.FromSeconds(90)
        };
    }

    public static HttpClient CreateLanClient(
        TimeSpan timeout,
        TimeSpan? connectTimeout = null,
        TimeSpan? pooledLifetime = null,
        TimeSpan? pooledIdleTimeout = null)
    {
        var handler = CreateLanHandler(connectTimeout, pooledLifetime, pooledIdleTimeout);
        return new HttpClient(handler, disposeHandler: true)
        {
            Timeout = timeout
        };
    }
}
