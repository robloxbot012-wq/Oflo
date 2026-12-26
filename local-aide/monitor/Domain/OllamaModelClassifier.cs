using System;
using System.Collections.Generic;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain;

/// <summary>
/// Pure streaming GGUF v2/v3 header & tensor-name classifier.
/// Seeks past multi-MB tokenizer.* KV arrays without allocating strings so tensor info tables
/// (MTP draft heads, hybrid SSM/linear_attn layers) are read accurately in <2 ms even on 15 MB headers.
/// </summary>
public static class OllamaModelClassifier
{
    private const uint GgufMagic = 0x46554747; // "GGUF" little-endian

    // GGUF metadata value types (spec v2/v3)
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

    public static GgufHeaderInfo? ReadGgufHeader(string filePath)
    {
        if (string.IsNullOrWhiteSpace(filePath) || !File.Exists(filePath)) return null;
        try
        {
            using var fs = new FileStream(filePath, FileMode.Open, FileAccess.Read, FileShare.ReadWrite, 65536);
            return ReadGgufHeader(fs);
        }
        catch
        {
            return null;
        }
    }

    public static GgufHeaderInfo? ReadGgufHeader(Stream stream)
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
            uint fileType = uint.MaxValue;
            bool hasChatTemplate = false;
            var intKvs = new Dictionary<string, long>(StringComparer.OrdinalIgnoreCase);

            for (ulong i = 0; i < kvCount; i++)
            {
                string key = ReadGgufString(br, maxKeepBytes: 512);
                uint valType = br.ReadUInt32();

                // Skip huge tokenizer/merges arrays directly by seeking without allocating
                if (key.StartsWith("tokenizer.ggml.", StringComparison.OrdinalIgnoreCase))
                {
                    if (key.Equals("tokenizer.chat_template", StringComparison.OrdinalIgnoreCase))
                        hasChatTemplate = true;
                    SkipGgufValue(br, valType);
                    continue;
                }

                if (key.Equals("tokenizer.chat_template", StringComparison.OrdinalIgnoreCase))
                {
                    hasChatTemplate = true;
                    SkipGgufValue(br, valType);
                    continue;
                }

                if (key.Equals("general.architecture", StringComparison.OrdinalIgnoreCase) && valType == TypeString)
                {
                    arch = ReadGgufString(br, maxKeepBytes: 128).Trim();
                    continue;
                }

                if (key.Equals("general.file_type", StringComparison.OrdinalIgnoreCase))
                {
                    if (TryReadScalarLong(br, valType, out long ft))
                        fileType = (uint)Math.Max(0, ft);
                    else
                        SkipGgufValue(br, valType);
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

                SkipGgufValue(br, valType);
            }

            // Read tensor info table to detect MTP tensors and hybrid SSM / linear_attn layers
            bool hasMtp = false;
            var linearLayers = new HashSet<int>();
            var attnLayers = new HashSet<int>();

            for (ulong t = 0; t < tensorCount && stream.Position < stream.Length; t++)
            {
                string name = ReadGgufString(br, maxKeepBytes: 256);
                uint nDims = br.ReadUInt32();
                long skipBytes = (long)nDims * 8L + 4L + 8L; // dims[u64] + ggml_type(u32) + offset(u64)
                if (skipBytes < 0 || stream.Position + skipBytes > stream.Length) break;
                stream.Seek(skipBytes, SeekOrigin.Current);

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
            long nextnLayers = GetIntKv(intKvs, $"{prefix}.nextn_predict_layers", 0);
            if (nextnLayers <= 0) nextnLayers = GetIntKv(intKvs, $"{prefix}.num_nextn_predict_layers", 0);
            if (nextnLayers <= 0) nextnLayers = GetIntKv(intKvs, $"{prefix}.mtp_layers", 0);
            if (nextnLayers <= 0) nextnLayers = GetIntKv(intKvs, $"{prefix}.mtp_num_hidden_layers", 0);
            if (nextnLayers > 0) hasMtp = true;

            // Compute exact full-attention KV layer count (for hybrid architectures like Qwen4 DeltaNet)
            int kvLayerCount = blockCount;
            if (linearLayers.Count > 0)
            {
                kvLayerCount = attnLayers.Count > 0
                    ? attnLayers.Count
                    : Math.Max(1, blockCount - linearLayers.Count);
            }

            string quant = MapGgufFileType(fileType);
            double paramB = EstimateParamBillions(stream.Length, quant);

            return new GgufHeaderInfo(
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
                ParamBillionsEst: paramB);
        }
        catch
        {
            return null;
        }
    }

    public static ModelCapabilityFlags ClassifyModel(string tag, GgufHeaderInfo? gguf, bool allShardsPresent)
    {
        string lowerTag = (tag ?? "").ToLowerInvariant();
        bool isBase = Regex.IsMatch(lowerTag, @"(^|[-:_/])(base|pt|pretrained)($|[-:_])")
                      || (gguf != null && !gguf.HasChatTemplate && !lowerTag.Contains("instruct") && !lowerTag.Contains("chat") && !lowerTag.Contains("coder"));
        bool isInstruct = !isBase;
        bool isMoe = (gguf?.ExpertCount ?? 0) > 1
                     || Regex.IsMatch(lowerTag, @"\b(a\d+b|moe|mixtral|deepseek-v|qwen4-35b-a3b)\b");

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
                FallbackReason: gguf == null ? "Non-GGUF or unreadable model blob" : "Missing shard blob on disk");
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

    public static double ParseParamBillionsFromTag(string tag, long sizeBytes, string quant)
    {
        var m = Regex.Match(tag ?? "", @"(\d+(?:\.\d+)?)\s*[bB](?:\b|[^a-zA-Z])");
        if (m.Success && double.TryParse(m.Groups[1].Value, System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out double b) && b > 0)
            return Math.Round(b, 1);
        return EstimateParamBillions(sizeBytes, quant);
    }

    public static double EstimateParamBillions(long sizeBytes, string quant)
    {
        if (sizeBytes <= 0) return 0;
        double bpw = (quant ?? "").ToUpperInvariant() switch
        {
            var q when q.Contains("IQ2") || q.Contains("Q2") => 2.5,
            var q when q.Contains("IQ3") || q.Contains("Q3") => 3.5,
            var q when q.Contains("IQ4") || q.Contains("Q4") => 4.6,
            var q when q.Contains("Q5") => 5.6,
            var q when q.Contains("Q6") => 6.6,
            var q when q.Contains("Q8") => 8.5,
            var q when q.Contains("F16") || q.Contains("BF16") => 16.0,
            _ => 4.8
        };
        double bytesPerParam = bpw / 8.0;
        return Math.Round(sizeBytes / (bytesPerParam * 1e9), 1);
    }

    private static bool IsGeometryKey(string key) =>
        key.EndsWith(".block_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".context_length", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".embedding_length", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.head_count", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.head_count_kv", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.key_length", StringComparison.OrdinalIgnoreCase)
        || key.EndsWith(".attention.value_length", StringComparison.OrdinalIgnoreCase)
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
        ulong len = br.ReadUInt64();
        if (len == 0) return "";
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

    private static void SkipGgufValue(BinaryReader br, uint valType)
    {
        int sz = FixedScalarSize(valType);
        if (sz > 0)
        {
            br.BaseStream.Seek(sz, SeekOrigin.Current);
            return;
        }
        if (valType == TypeString)
        {
            ulong len = br.ReadUInt64();
            br.BaseStream.Seek((long)len, SeekOrigin.Current);
            return;
        }
        if (valType == TypeArray)
        {
            uint elemType = br.ReadUInt32();
            ulong count = br.ReadUInt64();
            int elemSz = FixedScalarSize(elemType);
            if (elemSz > 0)
            {
                br.BaseStream.Seek((long)count * elemSz, SeekOrigin.Current);
            }
            else
            {
                for (ulong i = 0; i < count; i++)
                    SkipGgufValue(br, elemType);
            }
        }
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
        _ => "GGUF"
    };
}
