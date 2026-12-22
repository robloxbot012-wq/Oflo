using System;
using System.Net;
using System.Net.Http;
using System.Net.Http.Headers;
using System.Threading;
using System.Threading.Tasks;
using LocalAideMonitor.Domain;

namespace LocalAideMonitor.Services;

public sealed record PricingCatalogRefreshResult(
    bool Ok,
    bool NotModified,
    int ModelCount,
    string Message
);

/// <summary>
/// 24-hour ETag-cached LiteLLM model pricing catalog fetcher backing <see cref="ModelPricingService"/>.
/// Offline-safe: any network error preserves existing cached + embedded baseline pricing.
/// </summary>
public sealed class LiteLlmPricingCatalogService : IDisposable
{
    public const string DefaultLiteLlmUrl =
        "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json";

    public static readonly TimeSpan DefaultCacheTtl = TimeSpan.FromHours(24);

    private readonly ModelPricingService _pricingService;
    private readonly HttpClient _http;
    private readonly bool _ownsHttp;
    private readonly string _catalogUrl;

    public LiteLlmPricingCatalogService(
        ModelPricingService pricingService,
        HttpClient? httpClient = null,
        string? catalogUrl = null)
    {
        _pricingService = pricingService ?? throw new ArgumentNullException(nameof(pricingService));
        if (httpClient != null)
        {
            _http = httpClient;
            _ownsHttp = false;
        }
        else
        {
            _http = new HttpClient { Timeout = TimeSpan.FromSeconds(15) };
            _ownsHttp = true;
        }
        _catalogUrl = string.IsNullOrWhiteSpace(catalogUrl) ? DefaultLiteLlmUrl : catalogUrl.Trim();
    }

    public bool IsCacheFresh(TimeSpan? ttl = null)
    {
        var fetched = _pricingService.LiteLlmLastFetchedUtc;
        if (!fetched.HasValue || _pricingService.LiteLlmModelCount == 0)
            return false;
        return (DateTimeOffset.UtcNow - fetched.Value) < (ttl ?? DefaultCacheTtl);
    }

    public async Task<PricingCatalogRefreshResult> RefreshIfStaleAsync(
        bool force = false,
        CancellationToken ct = default)
    {
        if (!force && IsCacheFresh())
        {
            return new PricingCatalogRefreshResult(
                Ok: true,
                NotModified: true,
                ModelCount: _pricingService.LiteLlmModelCount,
                Message: "LiteLLM pricing cache is fresh (<24h).");
        }

        try
        {
            using var req = new HttpRequestMessage(HttpMethod.Get, _catalogUrl);
            req.Headers.UserAgent.ParseAdd("Oflo/2.0");
            string? etag = _pricingService.LiteLlmEtag;
            if (!force && !string.IsNullOrWhiteSpace(etag))
            {
                if (EntityTagHeaderValue.TryParse(etag, out var parsedTag))
                    req.Headers.IfNoneMatch.Add(parsedTag);
                else
                    req.Headers.TryAddWithoutValidation("If-None-Match", etag);
            }

            using var resp = await _http.SendAsync(req, ct);
            if (resp.StatusCode == HttpStatusCode.NotModified)
            {
                string? newEtag = resp.Headers.ETag?.ToString() ?? etag;
                _pricingService.TouchLiteLlmCacheTimestamp(newEtag);
                return new PricingCatalogRefreshResult(
                    Ok: true,
                    NotModified: true,
                    ModelCount: _pricingService.LiteLlmModelCount,
                    Message: "LiteLLM pricing catalog unchanged (HTTP 304).");
            }

            if (!resp.IsSuccessStatusCode)
            {
                return new PricingCatalogRefreshResult(
                    Ok: false,
                    NotModified: false,
                    ModelCount: _pricingService.LiteLlmModelCount,
                    Message: $"LiteLLM pricing fetch failed: HTTP {(int)resp.StatusCode}.");
            }

            string body = await resp.Content.ReadAsStringAsync(ct);
            string? respEtag = resp.Headers.ETag?.ToString();
            int count = _pricingService.IngestLiteLlmJson(body, respEtag, DateTimeOffset.UtcNow, persist: true);
            return new PricingCatalogRefreshResult(
                Ok: true,
                NotModified: false,
                ModelCount: count,
                Message: $"Updated LiteLLM pricing catalog ({count} models).");
        }
        catch (Exception ex)
        {
            return new PricingCatalogRefreshResult(
                Ok: false,
                NotModified: false,
                ModelCount: _pricingService.LiteLlmModelCount,
                Message: $"LiteLLM pricing offline ({ex.Message}); using cached/baseline rates.");
        }
    }

    public void Dispose()
    {
        if (_ownsHttp) _http.Dispose();
    }
}
