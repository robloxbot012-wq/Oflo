using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using System.Text.RegularExpressions;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;

namespace LocalAideMonitor.Domain;

/// <summary>
/// Pure streaming GGUF v2/v3 binary header, tensor parameter counter, and multi-shard completeness helper.
/// Zero Ollama API, CLI, or :11440 pull daemon dependencies.
/// </summary>
public static class GgufHeaderReader
{
    public const string SourceHuggingFace = "HuggingFace";
    public const string SourceLocalGguf = "Local GGUF";
    public const long DefaultMinStandaloneGgufBytes = 16L * 1024L * 1024L; // 16 MiB

    private const uint GgufMagic = 0x46554747; // "GGUF" little-endian

    private const uint TypeUint8 = 0;
    private const uint TypeInt8 = 1;
    private const uint TypeUint16 = 2;
    private const uint TypeInt16 = 3;
    private const uint TypeUint32 = 4;
    private const uint TypeInt32 = 5;
    private const uint TypeFloat32 = 6;
    private const uint TypeBool = 7;
    private const uint TypeString = 8;
    private const uint TypeArray = 9;
    private const uint TypeUint64 = 10;
    private const uint TypeInt64 = 11;
    private const uint TypeFloat64 = 12;

    private static readonly Regex ShardFileRx = new(
        @"^(?<stem>.+?)-(?<idx>\d{5})-of-(?<total>\d{5})\.gguf$",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    private static readonly Regex QuantTokenRx = new(
        @"(?<q>(?:UD[-_])?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_(?:K_(?:S|M|L|XL)|[01K])|TQ[12]_0|BF16|F16|F32))",
        RegexOptions.IgnoreCase | RegexOptions.Compiled);

    private static readonly Regex SizeLabelRx = new(
        @"(?<p>\d+(?:\.\d+)?)\s*[bB](?:\b|[^a-zA-Z])",
        RegexOptions.Compiled);

    public sealed record RawGgufMetadata(
        GgufHeaderInfo Header,
        string? GeneralName,
        string? GeneralSizeLabel,
        ulong TensorCount,
        ulong TotalTensorParams,
        int SplitNo,
        int SplitCount,
        ulong SplitTensorsCount);

    public static bool HasGgufMagicHeader(string? filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath)) return false;
        try
        {
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 16);
            if (fs.Length < 4) return false;
            Span<byte> buf = stackalloc byte[4];
            if (fs.Read(buf) < 4) return false;
            uint magic = BitConverter.ToUInt32(buf);
            return magic == GgufMagic;
        }
        catch
        {
            return false;
        }
    }

    public static GgufHeaderInfo? ReadGgufHeader(string filePath, long totalModelBytes = 0)
    {
        var meta = ReadGgufMetadata(filePath, totalModelBytes);
        return meta?.Header;
    }

    public static GgufHeaderInfo? ReadGgufHeader(Stream stream, long totalModelBytes = 0)
    {
        var meta = ReadGgufMetadata(stream, totalModelBytes);
        return meta?.Header;
    }

    public static RawGgufMetadata? ReadGgufMetadata(string filePath, long totalModelBytes = 0)
    {
        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath)) return null;
        try
        {
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 65536);
            return ReadGgufMetadata(fs, totalModelBytes > 0 ? totalModelBytes : fs.Length);
        }
        catch
        {
            return null;
        }
    }

    public static RawGgufMetadata? ReadGgufMetadata(Stream stream, long totalModelBytes = 0)
    {
        if (stream == null || !stream.CanRead || !stream.CanSeek) return null;
        try
        {
            using var br = new BinaryReader(stream, Encoding.UTF8, leaveOpen: true);
            if (stream.Length < 24) return null;

            uint magic = br.ReadUInt32();
            if (magic != GgufMagic) return null;

            uint version = br.ReadUInt32();
            if (version < 2 || version > 3) return null;

            ulong tensorCount = br.ReadUInt64();
            ulong kvCount = br.ReadUInt64();
            if (kvCount > 100_000 || tensorCount > 200_000) return null;

            string arch = "";
            string? generalName = null;
            string? generalSizeLabel = null;
            uint fileType = uint.MaxValue;
            bool hasChatTemplate = false;
            int splitNo = 0;
            int splitCount = 1;
            ulong splitTensorsCount = 0;
            ulong explicitParamCount = 0;
            var intKvs = new Dictionary<string, long>(StringComparer.OrdinalIgnoreCase);

            for (ulong i = 0; i < kvCount && stream.Position < stream.Length; i++)
            {
                string key = ReadGgufString(br, maxKeepBytes: 512);
                if (stream.Position + 4 > stream.Length) return null;
                uint valType = br.ReadUInt32();

                if (key.StartsWith("tokenizer.ggml.", StringComparison.OrdinalIgnoreCase))
                {
                    if (!SkipGgufValue(br, valType)) return null;
                    continue;
                }

                if (key.Equals("tokenizer.chat_template", StringComparison.OrdinalIgnoreCase))
                {
                    hasChatTemplate = true;
                    if (!SkipGgufValue(br, valType)) return null;
                    continue;
                }

                if (key.Equals("general.architecture", StringComparison.OrdinalIgnoreCase) && valType == TypeString)
                {
                    arch = ReadGgufString(br, maxKeepBytes: 128).Trim();
                    continue;
                }

                if (key.Equals("general.name", StringComparison.OrdinalIgnoreCase) && valType == TypeString)
                {
                    string n = ReadGgufString(br, maxKeepBytes: 256).Trim();
                    if (!string.IsNullOrEmpty(n)) generalName = n;
                    continue;
                }

                if (key.Equals("general.size_label", StringComparison.OrdinalIgnoreCase) && valType == TypeString)
                {
                    string sl = ReadGgufString(br, maxKeepBytes: 64).Trim();
                    if (!string.IsNullOrEmpty(sl)) generalSizeLabel = sl;
                    continue;
                }

                if (key.Equals("general.file_type", StringComparison.OrdinalIgnoreCase))
                {
                    if (TryReadScalarLong(br, valType, out long ft))
                        fileType = (uint)Math.Max(0, ft);
                    else if (!SkipGgufValue(br, valType))
                        return null;
                    continue;
                }

                if (key.Equals("general.parameter_count", StringComparison.OrdinalIgnoreCase))
                {
                    if (TryReadScalarLong(br, valType, out long pc) && pc > 0)
                        explicitParamCount = (ulong)pc;
                    else if (!SkipGgufValue(br, valType))
                        return null;
                    continue;
                }

                if (key.Equals("split.no", StringComparison.OrdinalIgnoreCase))
                {
                    if (TryReadScalarLong(br, valType, out long sn) && sn >= 0)
                        splitNo = (int)sn;
                    else if (!SkipGgufValue(br, valType))
                        return null;
                    continue;
                }

                if (key.Equals("split.count", StringComparison.OrdinalIgnoreCase))
                {
                    if (TryReadScalarLong(br, valType, out long sc) && sc >= 1)
                        splitCount = (int)sc;
                    else if (!SkipGgufValue(br, valType))
                        return null;
                    continue;
                }

                if (key.Equals("split.tensors.count", StringComparison.OrdinalIgnoreCase))
                {
                    if (TryReadScalarLong(br, valType, out long stc) && stc >= 0)
                        splitTensorsCount = (ulong)stc;
                    else if (!SkipGgufValue(br, valType))
                        return null;
                    continue;
                }

                if (IsGeometryKey(key))
                {
                    if (TryReadScalarLong(br, valType, out long v))
                    {
                        intKvs[key] = v;
                        continue;
                    }
                }

                if (!SkipGgufValue(br, valType)) return null;
            }

            bool hasMtp = false;
            var linearLayers = new HashSet<int>();
            var attnLayers = new HashSet<int>();
            ulong totalTensorParams = 0;

            for (ulong t = 0; t < tensorCount && stream.Position < stream.Length; t++)
            {
                string name = ReadGgufString(br, maxKeepBytes: 256);
                if (stream.Position + 4 > stream.Length) break;
                uint nDims = br.ReadUInt32();
                if (nDims > 8) break;
                long needed = (long)nDims * 8L + 4L + 8L;
                if (needed < 0 || stream.Position + needed > stream.Length) break;

                ulong elems = nDims > 0 ? 1UL : 0UL;
                for (uint d = 0; d < nDims; d++)
                {
                    ulong dim = br.ReadUInt64();
                    if (dim == 0) { elems = 0; }
                    else if (elems > 0 && dim <= ulong.MaxValue / elems) { elems *= dim; }
                }
                _ = br.ReadUInt32(); // ggml_type
                _ = br.ReadUInt64(); // offset

                if (elems > 0 && totalTensorParams <= ulong.MaxValue - elems)
                    totalTensorParams += elems;

                if (!hasMtp && (name.Contains(".mtp.", StringComparison.OrdinalIgnoreCase)
                    || name.StartsWith("mtp.", StringComparison.OrdinalIgnoreCase)
                    || name.Contains("nextn", StringComparison.OrdinalIgnoreCase)))
                {
                    hasMtp = true;
                }

                if (name.StartsWith("blk.", StringComparison.OrdinalIgnoreCase))
                {
                    int dot2 = name.IndexOf('.', 4);
                    if (dot2 > 4 && int.TryParse(name.AsSpan(4, dot2 - 4), out int layerIdx))
                    {
                        if (name.Contains("ssm", StringComparison.OrdinalIgnoreCase)
                            || name.Contains("linear_attn", StringComparison.OrdinalIgnoreCase))
                        {
                            linearLayers.Add(layerIdx);
                        }
                        else if (name.Contains("attn_k", StringComparison.OrdinalIgnoreCase)
                            || name.Contains("self_attn.k_proj", StringComparison.OrdinalIgnoreCase))
                        {
                            attnLayers.Add(layerIdx);
                        }
                    }
                }
            }

            string prefix = string.IsNullOrEmpty(arch) ? "llama" : arch;
            int blockCount = (int)GetIntKv(intKvs, $"{prefix}.block_count", 32);
            int headCount = (int)GetIntKv(intKvs, $"{prefix}.attention.head_count", 32);
            int headCountKv = (int)GetIntKv(intKvs, $"{prefix}.attention.head_count_kv", headCount);
            int embLen = (int)GetIntKv(intKvs, $"{prefix}.embedding_length", 4096);
            int fallbackHeadDim = headCount > 0 ? Math.Max(64, embLen / headCount) : 128;
            int headDimK = (int)GetIntKv(intKvs, $"{prefix}.attention.key_length", fallbackHeadDim);
            int headDimV = (int)GetIntKv(intKvs, $"{prefix}.attention.value_length", headDimK);
            int ctxLen = (int)GetIntKv(intKvs, $"{prefix}.context_length", 32768);
            int expertCount = (int)GetIntKv(intKvs, $"{prefix}.expert_count", 0);
            int expertUsed = (int)GetIntKv(intKvs, $"{prefix}.expert_used_count", 0);
            int kvLoraRank = (int)GetIntKv(intKvs, $"{prefix}.attention.kv_lora_rank", 0);
            int ropeDim = (int)GetIntKv(intKvs, $"{prefix}.rope.dimension_count", 0);
            long nextnLayers = GetIntKv(intKvs, $"{prefix}.nextn_predict_layers", 0);
            if (nextnLayers <= 0) nextnLayers = GetIntKv(intKvs, $"{prefix}.num_nextn_predict_layers", 0);
            if (nextnLayers <= 0) nextnLayers = GetIntKv(intKvs, $"{prefix}.mtp_layers", 0);
            if (nextnLayers <= 0) nextnLayers = GetIntKv(intKvs, $"{prefix}.mtp_num_hidden_layers", 0);
            if (nextnLayers > 0) hasMtp = true;

            int kvLayerCount = blockCount;
            if (linearLayers.Count > 0)
            {
                kvLayerCount = attnLayers.Count > 0
                    ? attnLayers.Count
                    : Math.Max(1, blockCount - linearLayers.Count);
            }

            string quant = MapGgufFileType(fileType);
            long effectiveBytes = totalModelBytes > 0 ? totalModelBytes : stream.Length;

            // Compute ParamBillions from explicit parameter_count, real tensor elements (when complete single-shard),
            // general.size_label, or total bytes with accurate quant bpw. Never fabricate for 0-tensor metadata shards!
            double paramB = 0.0;
            if (explicitParamCount > 0)
                paramB = Math.Round(explicitParamCount / 1e9, 2);
            else if (splitCount <= 1 && totalTensorParams >= 1_000_000UL)
                paramB = Math.Round(totalTensorParams / 1e9, 2);
            else if (!string.IsNullOrWhiteSpace(generalSizeLabel) && TryParseSizeLabelBillions(generalSizeLabel, out double slB))
                paramB = slB;
            else if (effectiveBytes >= DefaultMinStandaloneGgufBytes)
                paramB = EstimateParamBillions(effectiveBytes, quant);

            var extra = new Dictionary<string, System.Text.Json.JsonElement>();
            if (!string.IsNullOrWhiteSpace(generalName))
                extra["generalName"] = System.Text.Json.JsonSerializer.SerializeToElement(generalName);
            if (!string.IsNullOrWhiteSpace(generalSizeLabel))
                extra["sizeLabel"] = System.Text.Json.JsonSerializer.SerializeToElement(generalSizeLabel);

            var header = new GgufHeaderInfo(
                GgufVersion: version,
                Architecture: arch,
                Quantization: quant,
                BlockCount: Math.Max(1, blockCount),
                KvLayerCount: Math.Max(1, kvLayerCount),
                HeadCount: Math.Max(1, headCount),
                HeadCountKv: Math.Max(1, headCountKv),
                HeadDimK: Math.Max(32, headDimK),
                HeadDimV: Math.Max(32, headDimV),
                ContextLength: Math.Max(2048, ctxLen),
                ExpertCount: Math.Max(0, expertCount),
                ExpertUsedCount: Math.Max(0, expertUsed),
                HasMtpTensors: hasMtp,
                HasChatTemplate: hasChatTemplate,
                ParamBillionsEst: paramB,
                EmbeddingLength: embLen,
                KvLoraRank: kvLoraRank,
                RopeDim: ropeDim)
            {
                ExtraFields = extra.Count > 0 ? extra : null
            };

            return new RawGgufMetadata(header, generalName, generalSizeLabel, tensorCount, totalTensorParams, splitNo, splitCount, splitTensorsCount);
        }
        catch
        {
            return null;
        }
    }

    /// <summary>
    /// Inspects a set of shard paths (1 or more GGUF files belonging to the same model) and validates
    /// split completeness (<c>split.count</c>, contiguous 0..N-1 GGUF <c>split.no</c> values, non-zero tensor coverage).
    /// Missing indices are reported as 1-based human shard numbers (<c>1..=N</c>), matching oflo-core catalog JSON.
    /// </summary>
    public static (GgufShardState State, RawGgufMetadata? PrimaryMeta, long TotalBytes, double TotalParamBillions) InspectShardSet(
        IReadOnlyList<string> shardPaths,
        string rootDir = "")
    {
        if (shardPaths == null || shardPaths.Count == 0)
        {
            return (new GgufShardState(GgufShardStateKind.CorruptHeader, 0, 1, new[] { 1 }, 0, rootDir, "No GGUF files found."), null, 0, 0);
        }

        var existing = shardPaths
            .Where(p => !string.IsNullOrWhiteSpace(p) && File.Exists(p))
            .OrderBy(p => p, StringComparer.OrdinalIgnoreCase)
            .ToList();

        if (existing.Count == 0)
        {
            return (new GgufShardState(GgufShardStateKind.IncompleteShards, 0, shardPaths.Count, Enumerable.Range(1, shardPaths.Count).ToArray(), 0, rootDir, "Shard files missing on disk."), null, 0, 0);
        }

        long totalBytes = 0;
        foreach (var p in existing)
        {
            try { totalBytes += new FileInfo(p).Length; } catch { }
        }

        RawGgufMetadata? primary = null;
        int expectedCount = 1;
        var presentIndices = new HashSet<int>();
        ulong summedTensorParams = 0;
        ulong summedTensors = 0;

        foreach (var p in existing)
        {
            string fileName = Path.GetFileName(p);
            var rx = ShardFileRx.Match(fileName);
            int? fnIdx = null;
            int? fnTotal = null;
            if (rx.Success
                && int.TryParse(rx.Groups["idx"].Value, out int oneBasedIdx)
                && int.TryParse(rx.Groups["total"].Value, out int totalFromName)
                && totalFromName >= 1
                && oneBasedIdx >= 1)
            {
                fnIdx = oneBasedIdx - 1;
                fnTotal = totalFromName;
                expectedCount = Math.Max(expectedCount, totalFromName);
            }

            var meta = ReadGgufMetadata(p, totalBytes);
            if (meta == null)
            {
                return (new GgufShardState(GgufShardStateKind.CorruptHeader, existing.Count, expectedCount, Array.Empty<int>(), totalBytes, rootDir, $"Invalid GGUF header in {fileName}"), null, totalBytes, 0);
            }

            primary ??= meta;
            if (meta.SplitCount > expectedCount)
                expectedCount = meta.SplitCount;

            int shardIdx = meta.SplitCount > 1 ? meta.SplitNo : (fnIdx ?? 0);
            presentIndices.Add(shardIdx);
            summedTensors += meta.TensorCount;
            if (meta.TotalTensorParams > 0 && summedTensorParams <= ulong.MaxValue - meta.TotalTensorParams)
                summedTensorParams += meta.TotalTensorParams;
        }

        if (expectedCount > 1)
        {
            var missing = new List<int>();
            for (int i = 0; i < expectedCount; i++)
            {
                if (!presentIndices.Contains(i))
                    missing.Add(i + 1); // 1-based human shard index, matching oflo-core catalog
            }
            if (missing.Count > 0 || (primary != null && primary.SplitTensorsCount > 0 && summedTensors < primary.SplitTensorsCount))
            {
                return (new GgufShardState(
                    Kind: GgufShardStateKind.IncompleteShards,
                    Have: presentIndices.Count,
                    Expected: expectedCount,
                    MissingIndices: missing.ToArray(),
                    PresentBytes: totalBytes,
                    RootDir: rootDir,
                    Reason: missing.Count > 0
                        ? $"Missing {missing.Count} of {expectedCount} GGUF shard(s)."
                        : $"Incomplete tensor coverage ({summedTensors}/{primary?.SplitTensorsCount ?? 0} tensors)."),
                    primary,
                    totalBytes,
                    0.0); // Never fabricate ParamBillions for incomplete shard sets!
            }
        }

        double paramB = 0.0;
        if (summedTensorParams >= 1_000_000UL)
            paramB = Math.Round(summedTensorParams / 1e9, 2);
        else if (primary != null && primary.Header.ParamBillionsEst > 0)
            paramB = primary.Header.ParamBillionsEst;
        else if (primary != null && totalBytes >= DefaultMinStandaloneGgufBytes)
            paramB = EstimateParamBillions(totalBytes, primary.Header.Quantization);

        var completeState = new GgufShardState(
            Kind: GgufShardStateKind.Complete,
            Have: Math.Max(1, expectedCount),
            Expected: Math.Max(1, expectedCount),
            MissingIndices: Array.Empty<int>(),
            PresentBytes: totalBytes,
            RootDir: rootDir,
            Reason: null);

        return (completeState, primary, totalBytes, paramB);
    }

    public static ModelCapabilityFlags ClassifyModel(string tag, GgufHeaderInfo? gguf, bool allShardsPresent)
    {
        string lowerTag = (tag ?? "").ToLowerInvariant();
        bool isBase = Regex.IsMatch(lowerTag, @"(^|[-:_/])(base|pt|pretrained)($|[-:_])")
                      || (gguf != null && !gguf.HasChatTemplate && !lowerTag.Contains("instruct") && !lowerTag.Contains("chat") && !lowerTag.Contains("coder"));
        bool isInstruct = !isBase;
        bool isMoe = (gguf?.ExpertCount ?? 0) > 1
                     || Regex.IsMatch(lowerTag, @"\b(a\d+(?:\.\d+)?b|moe|\d+x\d+b)\b");

        if (!allShardsPresent || gguf == null)
        {
            return new ModelCapabilityFlags(
                SupportsDraftMtp: false,
                SupportsFlashAttn: true,
                SupportsUnifiedKv: false,
                CanStageForLlamaServer: false,
                IsInstruct: isInstruct,
                IsBaseModel: isBase,
                IsMoe: isMoe,
                FallbackReason: gguf == null ? "Non-GGUF or unreadable model file" : "Incomplete multi-shard GGUF set");
        }

        string arch = (gguf.Architecture ?? "").ToLowerInvariant();
        bool supportsFlash = arch != "gemma" && arch != "mamba";
        bool supportsMtp = gguf.HasMtpTensors;

        return new ModelCapabilityFlags(
            SupportsDraftMtp: supportsMtp,
            SupportsFlashAttn: supportsFlash,
            SupportsUnifiedKv: true,
            CanStageForLlamaServer: true,
            IsInstruct: isInstruct,
            IsBaseModel: isBase,
            IsMoe: isMoe,
            FallbackReason: null);
    }

    public static ModelExecutionClass ClassifyExecutionClass(bool isMoe, long totalBytes, long gpuTotalVramMb)
    {
        if (totalBytes <= 0) return ModelExecutionClass.Unknown;
        long gpuBytes = gpuTotalVramMb > 0 ? gpuTotalVramMb * 1024L * 1024L : 0L;
        bool oversized = gpuBytes > 0 && totalBytes > (long)(gpuBytes * 0.85);
        return (isMoe, oversized) switch
        {
            (false, false) => ModelExecutionClass.RegularDense,
            (true, false) => ModelExecutionClass.RegularMoe,
            (false, true) => ModelExecutionClass.OversizedDense,
            (true, true) => ModelExecutionClass.OversizedMoe
        };
    }

    public static double ParseParamBillionsFromTag(string tag, long sizeBytes, string quant)
    {
        var m = SizeLabelRx.Match(tag ?? "");
        if (m.Success && double.TryParse(m.Groups["p"].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double b) && b > 0)
            return Math.Round(b, 1);
        return EstimateParamBillions(sizeBytes, quant);
    }

    public static double EstimateParamBillions(long sizeBytes, string quant)
    {
        if (sizeBytes <= 0) return 0;
        double bpw = (quant ?? "").ToUpperInvariant() switch
        {
            var q when q.Contains("IQ1") || q.Contains("TQ1") => 1.75,
            var q when q.Contains("IQ2") || q.Contains("Q2") || q.Contains("TQ2") => 2.5,
            var q when q.Contains("IQ3") || q.Contains("Q3") => 3.5,
            var q when q.Contains("IQ4") || q.Contains("Q4") => 4.6,
            var q when q.Contains("Q5") => 5.6,
            var q when q.Contains("Q6") => 6.6,
            var q when q.Contains("Q8") => 8.5,
            var q when q.Contains("F16") || q.Contains("BF16") => 16.0,
            var q when q.Contains("F32") => 32.0,
            _ => 4.8
        };
        double bytesPerParam = bpw / 8.0;
        return Math.Round(sizeBytes / (bytesPerParam * 1e9), 1);
    }

    public static string ExtractQuantFromName(string? name)
    {
        if (string.IsNullOrWhiteSpace(name)) return "";
        var m = QuantTokenRx.Match(name);
        return m.Success ? m.Groups["q"].Value.ToUpperInvariant().Replace('-', '_') : "";
    }

    public static bool TryParseShardFileName(string fileName, out string stem, out int shardIndexZeroBased, out int totalShards)
    {
        var m = ShardFileRx.Match(fileName ?? "");
        if (m.Success
            && int.TryParse(m.Groups["idx"].Value, out int idx1)
            && int.TryParse(m.Groups["total"].Value, out int tot)
            && idx1 >= 1 && tot >= 1)
        {
            stem = m.Groups["stem"].Value;
            shardIndexZeroBased = idx1 - 1;
            totalShards = tot;
            return true;
        }
        stem = Path.GetFileNameWithoutExtension(fileName ?? "");
        shardIndexZeroBased = 0;
        totalShards = 1;
        return false;
    }

    public static string ResolveModelSource(OllamaModelDescriptor? desc)
    {
        if (desc == null) return SourceLocalGguf;
        if (desc.ShardPaths != null && desc.ShardPaths.Any(p =>
            p.Contains("huggingface", StringComparison.OrdinalIgnoreCase)
            || p.Contains("models--", StringComparison.OrdinalIgnoreCase)))
        {
            return SourceHuggingFace;
        }
        return SourceLocalGguf;
    }

    public static string? ResolveGeneralName(OllamaModelDescriptor? desc)
        => ResolveGeneralName(desc?.Gguf);

    public static string? ResolveGeneralName(GgufHeaderInfo? gguf)
    {
        if (gguf?.ExtraFields != null
            && gguf.ExtraFields.TryGetValue("generalName", out var el)
            && el.ValueKind == System.Text.Json.JsonValueKind.String)
        {
            string s = (el.GetString() ?? "").Trim();
            if (!string.IsNullOrEmpty(s)) return s;
        }
        return null;
    }

    private static bool TryParseSizeLabelBillions(string label, out double billions)
    {
        billions = 0;
        var m = SizeLabelRx.Match(label);
        if (m.Success && double.TryParse(m.Groups["p"].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out double val) && val > 0)
        {
            billions = Math.Round(val, 1);
            return true;
        }
        return false;
    }

    private static bool IsGeometryKey(string key) =>
        key.EndsWith(".block_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".context_length", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".embedding_length", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.head_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.head_count_kv", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.key_length", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.value_length", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.kv_lora_rank", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".rope.dimension_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".expert_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".expert_used_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".nextn_predict_layers", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".num_nextn_predict_layers", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".mtp_layers", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".mtp_num_hidden_layers", StringComparison.OrdinalIgnoreCase);

    private static long GetIntKv(Dictionary<string, long> map, string key, long fallback)
        => map.TryGetValue(key, out long val) && val > 0 ? val : fallback;

    private static string ReadGgufString(BinaryReader br, int maxKeepBytes)
    {
        if (br.BaseStream.Position + 8 > br.BaseStream.Length) return "";
        ulong len = br.ReadUInt64();
        if (len == 0) return "";
        if (len > (ulong)(br.BaseStream.Length - br.BaseStream.Position)) return "";
        if (len > (ulong)maxKeepBytes)
        {
            br.BaseStream.Seek((long)len, SeekOrigin.Current);
            return "";
        }
        byte[] buf = br.ReadBytes((int)len);
        return Encoding.UTF8.GetString(buf);
    }

    private static bool TryReadScalarLong(BinaryReader br, uint valType, out long value)
    {
        value = 0;
        int sz = FixedScalarSize(valType);
        if (sz <= 0 || br.BaseStream.Position + sz > br.BaseStream.Length) return false;
        switch (valType)
        {
            case TypeUint8: value = br.ReadByte(); return true;
            case TypeInt8: value = br.ReadSByte(); return true;
            case TypeUint16: value = br.ReadUInt16(); return true;
            case TypeInt16: value = br.ReadInt16(); return true;
            case TypeUint32: value = br.ReadUInt32(); return true;
            case TypeInt32: value = br.ReadInt32(); return true;
            case TypeUint64: value = (long)Math.Min(long.MaxValue, br.ReadUInt64()); return true;
            case TypeInt64: value = br.ReadInt64(); return true;
            default: return false;
        }
    }

    private static int FixedScalarSize(uint valType) => valType switch
    {
        TypeUint8 or TypeInt8 or TypeBool => 1,
        TypeUint16 or TypeInt16 => 2,
        TypeUint32 or TypeInt32 or TypeFloat32 => 4,
        TypeUint64 or TypeInt64 or TypeFloat64 => 8,
        _ => -1
    };

    private static bool SkipGgufValue(BinaryReader br, uint valType)
    {
        int sz = FixedScalarSize(valType);
        if (sz > 0)
        {
            if (br.BaseStream.Position + sz > br.BaseStream.Length) return false;
            br.BaseStream.Seek(sz, SeekOrigin.Current);
            return true;
        }
        if (valType == TypeString)
        {
            if (br.BaseStream.Position + 8 > br.BaseStream.Length) return false;
            ulong len = br.ReadUInt64();
            if (len > (ulong)(br.BaseStream.Length - br.BaseStream.Position)) return false;
            br.BaseStream.Seek((long)len, SeekOrigin.Current);
            return true;
        }
        if (valType == TypeArray)
        {
            if (br.BaseStream.Position + 12 > br.BaseStream.Length) return false;
            uint elemType = br.ReadUInt32();
            ulong count = br.ReadUInt64();
            if (count > 50_000_000UL) return false;
            int elemSz = FixedScalarSize(elemType);
            if (elemSz > 0)
            {
                ulong total = count * (ulong)elemSz;
                if (total > (ulong)(br.BaseStream.Length - br.BaseStream.Position)) return false;
                br.BaseStream.Seek((long)total, SeekOrigin.Current);
                return true;
            }
            for (ulong i = 0; i < count; i++)
            {
                if (!SkipGgufValue(br, elemType)) return false;
            }
            return true;
        }
        return false;
    }

    private static string MapGgufFileType(uint ft) => ft switch
    {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        36 => "TQ1_0",
        37 => "TQ2_0",
        _ => "GGUF"
    };
}

/// <summary>
/// Lightweight pure-GGUF local directory catalog fallback for offline/unit-test usage when
/// authoritative <c>oflo-mcp daemon :11438</c> is unavailable. Zero Ollama API, CLI, or :11440 pull daemon.
/// </summary>
public sealed class GgufModelCatalog
{
    public const string SourceHuggingFace = GgufHeaderReader.SourceHuggingFace;
    public const string SourceLocalGguf = GgufHeaderReader.SourceLocalGguf;

    private readonly OfloConfigStore _configStore;

    internal string[]? ModelDirsOverride { get; set; }
    internal Func<long>? GpuTotalVramMbProbeOverride { get; set; }
    internal long? MinStandaloneGgufBytesOverride { get; set; }

    public GgufModelCatalog(OfloConfigStore configStore)
    {
        _configStore = configStore ?? throw new ArgumentNullException(nameof(configStore));
    }

    public static string ResolveModelSource(OllamaModelDescriptor? descriptor)
    {
        if (descriptor == null) return SourceLocalGguf;
        if (descriptor.Gguf?.ExtraFields != null
            && descriptor.Gguf.ExtraFields.TryGetValue("source", out var srcEl)
            && srcEl.ValueKind == System.Text.Json.JsonValueKind.String)
        {
            string? explicitSrc = srcEl.GetString()?.Trim();
            if (!string.IsNullOrWhiteSpace(explicitSrc))
                return explicitSrc;
        }
        if (descriptor.ShardPaths != null)
        {
            foreach (string p in descriptor.ShardPaths)
            {
                if (string.IsNullOrWhiteSpace(p)) continue;
                string norm = p.Replace('/', '\\').ToLowerInvariant();
                if (norm.Contains(@"\huggingface\", StringComparison.Ordinal)
                    || norm.Contains(@"\models--", StringComparison.Ordinal)
                    || norm.Contains(@"\hf\", StringComparison.Ordinal))
                {
                    return SourceHuggingFace;
                }
            }
        }
        return SourceLocalGguf;
    }

    public static string? ResolveGeneralName(OllamaModelDescriptor? descriptor)
    {
        if (descriptor == null) return null;
        if (descriptor.ShardPaths is { Length: > 0 } && !string.IsNullOrWhiteSpace(descriptor.ShardPaths[0]))
        {
            var meta = GgufHeaderReader.ReadGgufMetadata(descriptor.ShardPaths[0], descriptor.SizeBytes);
            if (!string.IsNullOrWhiteSpace(meta?.GeneralName))
                return meta!.GeneralName;
        }
        return null;
    }

    public static string GetDefaultModelsDirectory()
    {
        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (!string.IsNullOrWhiteSpace(localAppData))
            return Path.Combine(localAppData, "Offload", "models");
        return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), "Offload", "models");
    }

    public static long ProbeLocalGpuTotalVramMb()
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "nvidia-smi",
                Arguments = "--query-gpu=memory.total --format=csv,noheader,nounits",
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            using var p = Process.Start(psi);
            if (p == null) return 0;
            string output = p.StandardOutput.ReadToEnd();
            if (!p.WaitForExit(2000))
            {
                try { p.Kill(); } catch { }
                return 0;
            }
            long maxMb = 0;
            foreach (var line in output.Split(new[] { '\r', '\n' }, StringSplitOptions.RemoveEmptyEntries))
            {
                if (long.TryParse(line.Trim(), NumberStyles.Integer, CultureInfo.InvariantCulture, out long mb) && mb > maxMb)
                    maxMb = mb;
            }
            return maxMb;
        }
        catch
        {
            return 0;
        }
    }

    public IReadOnlyList<UnifiedModelEntry> ScanUnifiedModels(long gpuTotalVramMb = 0, IEnumerable<string>? dirsOverride = null)
    {
        var cfg = _configStore.Load();
        if (gpuTotalVramMb <= 0)
            gpuTotalVramMb = GpuTotalVramMbProbeOverride?.Invoke() ?? 0;

        var dirs = ResolveScanDirectories(cfg, dirsOverride);
        long minBytes = MinStandaloneGgufBytesOverride ?? GgufHeaderReader.DefaultMinStandaloneGgufBytes;

        var groups = new Dictionary<string, (string Stem, string RootDir, string Source, List<string> Files)>(StringComparer.OrdinalIgnoreCase);

        foreach (var (root, source, maxDepth) in dirs)
        {
            if (!Directory.Exists(root)) continue;
            var visited = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string ggufPath in EnumerateGgufFilesSafe(root, maxDepth, visited))
            {
                string fileName = Path.GetFileName(ggufPath);
                if (IsExcludedAuxiliaryGguf(fileName)) continue;

                long fileLen = 0;
                try { fileLen = new FileInfo(ggufPath).Length; } catch { continue; }
                bool isShard = GgufHeaderReader.TryParseShardFileName(fileName, out string stem, out _, out int totalShards);
                // Allow metadata-only first shards (e.g. 5 MB shard 1 of 5) through so incomplete shard sets are surfaced!
                if (!isShard && fileLen < minBytes && !MinStandaloneGgufBytesOverride.HasValue)
                {
                    if (!GgufHeaderReader.HasGgufMagicHeader(ggufPath)) continue;
                }
                else if (MinStandaloneGgufBytesOverride.HasValue && fileLen < MinStandaloneGgufBytesOverride.Value && !isShard)
                {
                    continue;
                }

                if (!GgufHeaderReader.HasGgufMagicHeader(ggufPath)) continue;

                string parent = Path.GetDirectoryName(ggufPath) ?? root;
                string groupKey = $"{parent}|{stem}";
                if (!groups.TryGetValue(groupKey, out var grp))
                {
                    grp = (stem, parent, source, new List<string>());
                    groups[groupKey] = grp;
                }
                grp.Files.Add(ggufPath);
            }
        }

        var entries = new List<UnifiedModelEntry>();
        var seenTags = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        foreach (var grp in groups.Values)
        {
            var (shardState, meta, totalBytes, paramB) = GgufHeaderReader.InspectShardSet(grp.Files, grp.RootDir);
            string tag = $"gguf/{grp.Stem}";
            if (!seenTags.Add(tag)) continue;

            string family = meta?.Header.Architecture ?? "unknown";
            if (string.IsNullOrWhiteSpace(family)) family = "unknown";

            string quant = !string.IsNullOrWhiteSpace(meta?.Header.Quantization) && !meta!.Header.Quantization.Equals("GGUF", StringComparison.OrdinalIgnoreCase)
                ? meta.Header.Quantization
                : GgufHeaderReader.ExtractQuantFromName(grp.Stem);
            if (string.IsNullOrWhiteSpace(quant)) quant = "GGUF";

            var caps = GgufHeaderReader.ClassifyModel(tag, meta?.Header, shardState.IsComplete);
            var modelClass = shardState.IsComplete
                ? GgufHeaderReader.ClassifyExecutionClass(caps.IsMoe, totalBytes, gpuTotalVramMb)
                : ModelExecutionClass.Unknown;

            string displayName = !string.IsNullOrWhiteSpace(meta?.GeneralName) ? meta!.GeneralName! : grp.Stem;
            int nativeCtx = meta?.Header.ContextLength ?? 32768;

            entries.Add(new UnifiedModelEntry(
                Id: tag,
                Tag: tag,
                DisplayName: displayName,
                Family: family,
                Quant: quant,
                TotalBytes: totalBytes,
                ParamBillions: paramB,
                NativeContextLength: nativeCtx,
                ShardState: shardState,
                ModelClass: modelClass,
                ShardPaths: grp.Files.OrderBy(p => p, StringComparer.OrdinalIgnoreCase).ToArray(),
                IsMoe: caps.IsMoe,
                IsInstruct: caps.IsInstruct,
                IsBaseModel: caps.IsBaseModel,
                HasMtpTensors: caps.SupportsDraftMtp,
                Source: grp.Source,
                Digest: "",
                Gguf: meta?.Header));
        }

        return entries
            .OrderByDescending(m => m.Tag.Equals(cfg.ActiveModel.Tag, StringComparison.OrdinalIgnoreCase))
            .ThenByDescending(m => m.ShardState.IsComplete)
            .ThenBy(m => m.Tag, StringComparer.OrdinalIgnoreCase)
            .ToList();
    }

    public IReadOnlyList<OllamaModelDescriptor> ScanInstalledModels(
        long gpuTotalVramMb = 0,
        string? modelsDirOverride = null,
        bool forceRefresh = false,
        IEnumerable<string>? dirsOverride = null)
    {
        _ = forceRefresh;
        IEnumerable<string>? effectiveDirs = dirsOverride;
        if (effectiveDirs == null && !string.IsNullOrWhiteSpace(modelsDirOverride))
            effectiveDirs = new[] { modelsDirOverride! };
        return ScanUnifiedModels(gpuTotalVramMb, effectiveDirs)
            .Select(e => e.ToDescriptor(gpuTotalVramMb))
            .ToList();
    }

    public OllamaModelDescriptor? FindByTag(string tag, long gpuTotalVramMb = 0, IEnumerable<string>? dirsOverride = null)
    {
        if (string.IsNullOrWhiteSpace(tag)) return null;
        string needle = tag.Trim();
        var all = ScanInstalledModels(gpuTotalVramMb, dirsOverride: dirsOverride);
        return all.FirstOrDefault(m => m.Tag.Equals(needle, StringComparison.OrdinalIgnoreCase))
            ?? all.FirstOrDefault(m => m.Tag.Equals($"gguf/{needle}", StringComparison.OrdinalIgnoreCase));
    }

    public bool DeleteModel(string tag, out string message)
    {
        message = "";
        var found = FindByTag(tag);
        if (found == null || found.ShardPaths == null || found.ShardPaths.Length == 0)
        {
            message = $"Model '{tag}' not found on disk.";
            return false;
        }
        try
        {
            foreach (string path in found.ShardPaths)
            {
                if (File.Exists(path)) File.Delete(path);
            }
            message = $"Deleted '{found.Tag}'.";
            return true;
        }
        catch (Exception ex)
        {
            message = $"Delete failed: {ex.Message}";
            return false;
        }
    }

    private List<(string Path, string Source, int MaxDepth)> ResolveScanDirectories(OfloConfig cfg, IEnumerable<string>? dirsOverride)
    {
        var result = new List<(string Path, string Source, int MaxDepth)>();
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);

        void Add(string? dir, string source, int depth)
        {
            if (string.IsNullOrWhiteSpace(dir)) return;
            try
            {
                string full = Path.GetFullPath(dir.Trim().Trim('"'));
                if (!Directory.Exists(full)) return;
                if (seen.Add(EnvironmentDiscoveryService.NormalizeDirKey(full)))
                    result.Add((full, source, depth));
            }
            catch { }
        }

        if (dirsOverride != null)
        {
            foreach (string d in dirsOverride) Add(d, GgufHeaderReader.SourceLocalGguf, 5);
            return result;
        }
        if (ModelDirsOverride != null)
        {
            foreach (string d in ModelDirsOverride) Add(d, GgufHeaderReader.SourceLocalGguf, 5);
            return result;
        }

        if (cfg.GgufModelDirs != null)
        {
            foreach (string d in cfg.GgufModelDirs) Add(d, GgufHeaderReader.SourceLocalGguf, 5);
        }

        // Legacy OllamaModelsDir treated as additional local GGUF folder if user had pointed it at GGUFs
        if (!string.IsNullOrWhiteSpace(cfg.OllamaModelsDir))
            Add(cfg.OllamaModelsDir, GgufHeaderReader.SourceLocalGguf, 4);

        Add(GetDefaultModelsDirectory(), GgufHeaderReader.SourceLocalGguf, 5);

        foreach (var discovered in EnvironmentDiscoveryService.DiscoverLocalGgufScanRoots(cfg, null, null))
        {
            Add(discovered.Path, discovered.DefaultSource, discovered.MaxDepth);
        }

        return result;
    }

    private static bool IsExcludedAuxiliaryGguf(string fileName)
    {
        string lower = (fileName ?? "").ToLowerInvariant();
        return lower.Contains("mmproj", StringComparison.Ordinal)
            || lower.Contains("lora", StringComparison.Ordinal)
            || lower.Contains("adapter", StringComparison.Ordinal)
            || lower.Contains("imatrix", StringComparison.Ordinal)
            || lower.EndsWith(".tmp", StringComparison.Ordinal)
            || lower.EndsWith(".part", StringComparison.Ordinal);
    }

    private static IEnumerable<string> EnumerateGgufFilesSafe(string root, int maxDepth, HashSet<string> visited)
    {
        var files = new List<string>();
        void Walk(string dir, int depth)
        {
            if (depth > maxDepth) return;
            string key = EnvironmentDiscoveryService.NormalizeDirKey(dir);
            if (!visited.Add(key)) return;
            try
            {
                foreach (string f in Directory.EnumerateFiles(dir, "*.gguf", SearchOption.TopDirectoryOnly))
                    files.Add(f);
                if (depth < maxDepth)
                {
                    foreach (string sub in Directory.EnumerateDirectories(dir))
                    {
                        string name = Path.GetFileName(sub);
                        if (string.IsNullOrWhiteSpace(name)
                            || name.Equals(".staging", StringComparison.OrdinalIgnoreCase)
                            || name.Equals(".git", StringComparison.OrdinalIgnoreCase)
                            || name.Equals("node_modules", StringComparison.OrdinalIgnoreCase))
                        {
                            continue;
                        }
                        Walk(sub, depth + 1);
                    }
                }
            }
            catch { }
        }
        Walk(root, 0);
        return files;
    }
}
