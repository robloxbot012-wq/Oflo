using System;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

public readonly record struct ModelRate(
    decimal UncachedInputPer1M,
    decimal CacheReadPer1M,
    decimal OutputPer1M);

public static class PricingTable
{
    public static readonly ModelRate DefaultCloudRate = new(1.50m, 0.25m, 7.50m);

    public static ModelRate ResolveRate(string? rawModelId, ModelFamily family)
    {
        string lower = (rawModelId ?? string.Empty).Trim().ToLowerInvariant();

        if (family == ModelFamily.QwenLocal || lower.StartsWith("qwen"))
            return new ModelRate(0m, 0m, 0m);

        if (lower.StartsWith("gemini-4-neon") || lower.StartsWith("gemini-helium") || lower.StartsWith("gemini-4-helium"))
            return new ModelRate(1.25m, 0.31m, 10.00m);
        if (lower.StartsWith("gemini-4-hydrogen"))
            return new ModelRate(0.30m, 0.075m, 2.50m);
        if (lower.StartsWith("gemini-4-carbon"))
            return new ModelRate(2.50m, 0.625m, 15.00m);
        if (lower.StartsWith("gemini-2.5-pro") || lower.StartsWith("gemini-3"))
            return new ModelRate(1.25m, 0.31m, 10.00m);
        if (lower.StartsWith("gemini-2.5-flash") || lower.StartsWith("gemini-2.0-flash"))
            return new ModelRate(0.15m, 0.0375m, 0.60m);

        if (lower.StartsWith("grok-4.7") || lower.StartsWith("grok-4.6") || lower.StartsWith("grok-4"))
            return new ModelRate(3.00m, 0.75m, 15.00m);
        if (lower.StartsWith("grok-3-mini") || lower.StartsWith("grok-code"))
            return new ModelRate(0.30m, 0.075m, 0.50m);

        if (lower.StartsWith("claude-opus"))
            return new ModelRate(15.00m, 1.50m, 75.00m);
        if (lower.StartsWith("claude-sonnet"))
            return new ModelRate(3.00m, 0.30m, 15.00m);
        if (lower.StartsWith("claude-haiku"))
            return new ModelRate(0.80m, 0.08m, 4.00m);

        if (lower.StartsWith("gpt-5") || lower.StartsWith("o3") || lower.StartsWith("o4"))
            return new ModelRate(2.50m, 0.625m, 10.00m);
        if (lower.StartsWith("gpt-4"))
            return new ModelRate(2.00m, 0.50m, 8.00m);

        return family switch
        {
            ModelFamily.Gemini => new ModelRate(1.25m, 0.31m, 10.00m),
            ModelFamily.Grok => new ModelRate(3.00m, 0.75m, 15.00m),
            ModelFamily.Claude => new ModelRate(3.00m, 0.30m, 15.00m),
            ModelFamily.OpenAi => new ModelRate(2.00m, 0.50m, 8.00m),
            _ => DefaultCloudRate
        };
    }

    public static decimal EstimateCostUsd(
        string? rawModelId,
        ModelFamily family,
        long uncachedInputTokens,
        long cacheReadTokens,
        long outputTokens)
    {
        var rate = ResolveRate(rawModelId, family);
        return (uncachedInputTokens * rate.UncachedInputPer1M
              + cacheReadTokens * rate.CacheReadPer1M
              + outputTokens * rate.OutputPer1M) / 1_000_000m;
    }

    public static decimal ComputeLocalAvoidedCloudCostUsd(
        long uncachedInputTokens,
        long cacheReadTokens,
        long outputTokens,
        decimal referenceInputRatePer1M,
        decimal referenceOutputRatePer1M)
    {
        decimal cacheRate = referenceInputRatePer1M * 0.25m;
        return (uncachedInputTokens * referenceInputRatePer1M
              + cacheReadTokens * cacheRate
              + outputTokens * referenceOutputRatePer1M) / 1_000_000m;
    }
}
