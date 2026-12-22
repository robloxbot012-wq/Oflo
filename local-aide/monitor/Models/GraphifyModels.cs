using System;
using System.Collections.Generic;
using System.Text.Json.Serialization;

namespace LocalAideMonitor.Models;

public enum WorkflowViewMode
{
    Workflow = 0,
    Graphify = 1,
    Split = 2
}

public sealed class TouchedFileInputDto
{
    [JsonPropertyName("path")] public string Path { get; set; } = "";
    [JsonPropertyName("kind")] public string Kind { get; set; } = "read";
}

public sealed class GraphProjectionRequestDto
{
    [JsonPropertyName("expandedCommunities")] public List<int> ExpandedCommunities { get; set; } = new();
    [JsonPropertyName("searchQuery")] public string SearchQuery { get; set; } = "";
    [JsonPropertyName("touchedFiles")] public List<TouchedFileInputDto> TouchedFiles { get; set; } = new();
    [JsonPropertyName("touchedOnly")] public bool TouchedOnly { get; set; }
    [JsonPropertyName("forceReload")] public bool ForceReload { get; set; }
    [JsonPropertyName("maxSymbolsPerCommunity")] public int MaxSymbolsPerCommunity { get; set; } = 160;
}

public sealed class GraphStatsDto
{
    [JsonPropertyName("totalNodes")] public int TotalNodes { get; set; }
    [JsonPropertyName("totalEdges")] public int TotalEdges { get; set; }
    [JsonPropertyName("totalCommunities")] public int TotalCommunities { get; set; }
    [JsonPropertyName("codeFiles")] public int CodeFiles { get; set; }
    [JsonPropertyName("visibleCommunities")] public int VisibleCommunities { get; set; }
    [JsonPropertyName("visibleSymbols")] public int VisibleSymbols { get; set; }
}

public sealed class CommunityNodeDto
{
    [JsonPropertyName("id")] public int Id { get; set; }
    [JsonPropertyName("name")] public string Name { get; set; } = "";
    [JsonPropertyName("nodeCount")] public int NodeCount { get; set; }
    [JsonPropertyName("fileCount")] public int FileCount { get; set; }
    [JsonPropertyName("x")] public float X { get; set; }
    [JsonPropertyName("y")] public float Y { get; set; }
    [JsonPropertyName("radius")] public float Radius { get; set; }
    [JsonPropertyName("expanded")] public bool Expanded { get; set; }
    [JsonPropertyName("touchedByChat")] public bool TouchedByChat { get; set; }
    [JsonPropertyName("touchKind")] public string TouchKind { get; set; } = "";
    [JsonPropertyName("touchedCount")] public int TouchedCount { get; set; }
    [JsonPropertyName("searchMatched")] public bool SearchMatched { get; set; }
    [JsonPropertyName("topFiles")] public List<string> TopFiles { get; set; } = new();
}

public sealed class CommunityEdgeDto
{
    [JsonPropertyName("sourceId")] public int SourceId { get; set; }
    [JsonPropertyName("targetId")] public int TargetId { get; set; }
    [JsonPropertyName("weight")] public int Weight { get; set; }
    [JsonPropertyName("touched")] public bool Touched { get; set; }
}

public sealed class SymbolNodeDto
{
    [JsonPropertyName("id")] public string Id { get; set; } = "";
    [JsonPropertyName("label")] public string Label { get; set; } = "";
    [JsonPropertyName("communityId")] public int CommunityId { get; set; }
    [JsonPropertyName("sourceFile")] public string SourceFile { get; set; } = "";
    [JsonPropertyName("sourceLocation")] public string SourceLocation { get; set; } = "";
    [JsonPropertyName("fileType")] public string FileType { get; set; } = "";
    [JsonPropertyName("callable")] public bool Callable { get; set; }
    [JsonPropertyName("x")] public float X { get; set; }
    [JsonPropertyName("y")] public float Y { get; set; }
    [JsonPropertyName("degree")] public int Degree { get; set; }
    [JsonPropertyName("touchedByChat")] public bool TouchedByChat { get; set; }
    [JsonPropertyName("touchKind")] public string TouchKind { get; set; } = "";
    [JsonPropertyName("searchMatched")] public bool SearchMatched { get; set; }
}

public sealed class SymbolEdgeDto
{
    [JsonPropertyName("sourceId")] public string SourceId { get; set; } = "";
    [JsonPropertyName("targetId")] public string TargetId { get; set; } = "";
    [JsonPropertyName("relation")] public string Relation { get; set; } = "";
    [JsonPropertyName("weight")] public float Weight { get; set; }
    [JsonPropertyName("touched")] public bool Touched { get; set; }
}

public sealed class GraphProjectionDto
{
    [JsonPropertyName("ok")] public bool Ok { get; set; }
    [JsonPropertyName("status")] public string Status { get; set; } = "missing";
    [JsonPropertyName("error")] public string? Error { get; set; }
    [JsonPropertyName("repoRoot")] public string RepoRoot { get; set; } = "";
    [JsonPropertyName("repoName")] public string RepoName { get; set; } = "";
    [JsonPropertyName("revision")] public long Revision { get; set; }
    [JsonPropertyName("structuralHash")] public string StructuralHash { get; set; } = "";
    [JsonPropertyName("updatedAtUnix")] public double UpdatedAtUnix { get; set; }
    [JsonPropertyName("deltaSummary")] public string DeltaSummary { get; set; } = "";
    [JsonPropertyName("graphHtmlExists")] public bool GraphHtmlExists { get; set; }
    [JsonPropertyName("graphHtmlPath")] public string GraphHtmlPath { get; set; } = "";
    [JsonPropertyName("stats")] public GraphStatsDto Stats { get; set; } = new();
    [JsonPropertyName("communities")] public List<CommunityNodeDto> Communities { get; set; } = new();
    [JsonPropertyName("communityEdges")] public List<CommunityEdgeDto> CommunityEdges { get; set; } = new();
    [JsonPropertyName("expandedNodes")] public List<SymbolNodeDto> ExpandedNodes { get; set; } = new();
    [JsonPropertyName("expandedEdges")] public List<SymbolEdgeDto> ExpandedEdges { get; set; } = new();
    [JsonPropertyName("matchedCount")] public int MatchedCount { get; set; }
    [JsonPropertyName("touchedNodeCount")] public int TouchedNodeCount { get; set; }
    [JsonPropertyName("computeMs")] public double ComputeMs { get; set; }

    public static GraphProjectionDto Empty(string status, string? error = null, string repoRoot = "") => new()
    {
        Ok = status != "error",
        Status = status,
        Error = error,
        RepoRoot = repoRoot
    };
}

public sealed class GraphInteractionState
{
    public double PanX { get; set; }
    public double PanY { get; set; }
    public double Zoom { get; set; } = 1.0;
    public HashSet<int> ExpandedCommunities { get; } = new();
    public string SearchQuery { get; set; } = "";
    public bool TouchedOnly { get; set; }
    public int? SelectedCommunityId { get; set; }
    public string? SelectedSymbolId { get; set; }
    public int? HoveredCommunityId { get; set; }
    public string? HoveredSymbolId { get; set; }
}
