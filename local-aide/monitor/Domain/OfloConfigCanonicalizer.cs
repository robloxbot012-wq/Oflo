using System;
using System.Collections.Generic;
using System.Linq;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

/// <summary>
/// Produces a deterministic canonical SHA-256 hash of <see cref="OfloConfig"/> while stripping
/// volatile metadata fields (<c>configVersion</c>, <c>updatedUtc</c>, <c>evaluatedUtc</c>) so
/// idempotent saves never spuriously bump <see cref="OfloConfig.ConfigVersion"/>.
/// </summary>
public static class OfloConfigCanonicalizer
{
    private static readonly HashSet<string> VolatilePropertyNames = new(StringComparer.OrdinalIgnoreCase)
    {
        "configVersion",
        "updatedUtc",
        "evaluatedUtc"
    };

    private static readonly JsonSerializerOptions CanonicalSerializeOpts = new()
    {
        WriteIndented = false
    };

    public static string ComputeCanonicalJson(OfloConfig config)
    {
        if (config == null) throw new ArgumentNullException(nameof(config));
        var node = JsonSerializer.SerializeToNode(config, CanonicalSerializeOpts);
        var normalized = NormalizeNode(node);
        return normalized?.ToJsonString(CanonicalSerializeOpts) ?? "{}";
    }

    public static string ComputeCanonicalHash(OfloConfig config)
    {
        string canonicalJson = ComputeCanonicalJson(config);
        byte[] bytes = Encoding.UTF8.GetBytes(canonicalJson);
        byte[] hash = SHA256.HashData(bytes);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    public static bool HasSemanticChanges(OfloConfig? previous, OfloConfig next)
    {
        if (previous == null) return true;
        return !string.Equals(
            ComputeCanonicalHash(previous),
            ComputeCanonicalHash(next),
            StringComparison.Ordinal);
    }

    private static JsonNode? NormalizeNode(JsonNode? node)
    {
        if (node == null) return null;

        if (node is JsonObject obj)
        {
            var sorted = new JsonObject();
            foreach (var kv in obj.OrderBy(k => k.Key, StringComparer.Ordinal))
            {
                if (VolatilePropertyNames.Contains(kv.Key))
                    continue;
                sorted[kv.Key] = NormalizeNode(kv.Value);
            }
            return sorted;
        }

        if (node is JsonArray arr)
        {
            var copy = new JsonArray();
            foreach (var item in arr)
            {
                copy.Add(NormalizeNode(item));
            }
            return copy;
        }

        return JsonNode.Parse(node.ToJsonString(CanonicalSerializeOpts));
    }
}
