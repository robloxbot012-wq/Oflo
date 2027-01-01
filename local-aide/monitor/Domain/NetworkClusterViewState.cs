using System;
using LocalAideMonitor.Models;

namespace LocalAideMonitor.Domain
{
    public enum BasicMachineMode
    {
        ThisPcOnly,
        MainServer,
        ClientOrHost
    }

    public sealed record NetworkClusterViewState(
        BasicMachineMode MachineMode,
        bool IsMultiNodePoolEnabled,
        bool ContributeHostHardware,
        string BasicLinkModeKey,
        bool ShowMultiNodePoolSwitch,
        bool ShowContributeHardwareToggle,
        bool ShowNetworkLinkMode,
        bool ShowServerPairingCard,
        bool ShowClientPairingCard,
        bool ShowSyncedContextCard,
        bool ShowPeerPoolSummary,
        bool ShowAdvancedClusterSection,
        bool ShowAdvancedTransportSection,
        bool ShowAdvancedStorageLeaseSection,
        bool ShowAdvancedAutoEngineSection,
        bool ShowAdvancedRooflineSection
    )
    {
        public static BasicMachineMode ResolveMachineMode(OfloConfig cfg)
        {
            return cfg.Role switch
            {
                OfloRole.Standalone => BasicMachineMode.ThisPcOnly,
                OfloRole.Host => BasicMachineMode.MainServer,
                OfloRole.Client => BasicMachineMode.ClientOrHost,
                OfloRole.Cluster => cfg.Cluster.EffectiveIsServer() ? BasicMachineMode.MainServer : BasicMachineMode.ClientOrHost,
                _ => BasicMachineMode.ThisPcOnly
            };
        }

        public static string ResolveBasicLinkModeKey(OfloConfig cfg)
        {
            return cfg.Cluster.TransportMode switch
            {
                ClusterTransportMode.Auto => "auto",
                ClusterTransportMode.EthernetDirect => "ethernet",
                ClusterTransportMode.EthernetSwitch => "ethernet",
                ClusterTransportMode.MixedLan => "mixed",
                ClusterTransportMode.WifiLan => "wifi",
                _ => cfg.NetworkLinkMode switch
                {
                    ClusterNetworkLinkMode.Ethernet => "ethernet",
                    ClusterNetworkLinkMode.Lan => "mixed",
                    ClusterNetworkLinkMode.Wifi => "wifi",
                    _ => "auto"
                }
            };
        }

        public static (ClusterTransportMode TransportMode, ClusterNetworkLinkMode LinkMode) ProjectBasicLinkMode(
            string basicLinkKey,
            ClusterTransportMode currentTransportMode)
        {
            return basicLinkKey switch
            {
                "ethernet" => (
                    currentTransportMode == ClusterTransportMode.EthernetSwitch
                        ? ClusterTransportMode.EthernetSwitch
                        : ClusterTransportMode.EthernetDirect,
                    ClusterNetworkLinkMode.Ethernet
                ),
                "mixed" or "lan" => (ClusterTransportMode.MixedLan, ClusterNetworkLinkMode.Lan),
                "wifi" => (ClusterTransportMode.WifiLan, ClusterNetworkLinkMode.Wifi),
                _ => (ClusterTransportMode.Auto, ClusterNetworkLinkMode.Lan)
            };
        }

        public static OfloConfig ApplyMachineMode(
            OfloConfig cfg,
            BasicMachineMode mode,
            bool? multiNodePoolOverride = null,
            bool? contributeHardwareOverride = null)
        {
            switch (mode)
            {
                case BasicMachineMode.ThisPcOnly:
                    return cfg with
                    {
                        Role = OfloRole.Standalone,
                        Cluster = cfg.Cluster with { Enabled = false }
                    };

                case BasicMachineMode.MainServer:
                {
                    bool multiNode = multiNodePoolOverride ?? (cfg.Role == OfloRole.Cluster && cfg.Cluster.Enabled);
                    return cfg with
                    {
                        Role = multiNode ? OfloRole.Cluster : OfloRole.Host,
                        Cluster = cfg.Cluster with
                        {
                            Enabled = multiNode,
                            NodeMode = ClusterMachineRole.Server,
                            IsCoordinator = true
                        }
                    };
                }

                case BasicMachineMode.ClientOrHost:
                {
                    // Preserve contribution only when already a Cluster Host. Switching
                    // from Standalone, LAN Host, or Cluster Server must land as Client
                    // unless the contribute toggle is used explicitly.
                    bool alreadyClusterHost = cfg.Role == OfloRole.Cluster && !cfg.Cluster.EffectiveIsServer();
                    bool contribute = contributeHardwareOverride
                        ?? (alreadyClusterHost && cfg.Cluster.ContributeHostHardware);
                    return cfg with
                    {
                        Role = contribute ? OfloRole.Cluster : OfloRole.Client,
                        Cluster = cfg.Cluster with
                        {
                            Enabled = contribute,
                            NodeMode = ClusterMachineRole.Host,
                            IsCoordinator = false,
                            ContributeHostHardware = contribute
                        }
                    };
                }

                default:
                    return cfg;
            }
        }

        public static NetworkClusterViewState Compute(OfloConfig cfg, bool isAdvanced, bool hasPairedHost = false)
        {
            var machineMode = ResolveMachineMode(cfg);
            bool isMultiNode = cfg.Role == OfloRole.Cluster && cfg.Cluster.Enabled;
            bool contribute = cfg.Role == OfloRole.Cluster && cfg.Cluster.ContributeHostHardware;
            string basicLinkKey = ResolveBasicLinkModeKey(cfg);
            bool paired = hasPairedHost || cfg.LanHost != null;

            return machineMode switch
            {
                BasicMachineMode.ThisPcOnly => new NetworkClusterViewState(
                    MachineMode: BasicMachineMode.ThisPcOnly,
                    IsMultiNodePoolEnabled: false,
                    ContributeHostHardware: false,
                    BasicLinkModeKey: basicLinkKey,
                    ShowMultiNodePoolSwitch: false,
                    ShowContributeHardwareToggle: false,
                    ShowNetworkLinkMode: false,
                    ShowServerPairingCard: false,
                    ShowClientPairingCard: false,
                    ShowSyncedContextCard: false,
                    ShowPeerPoolSummary: false,
                    ShowAdvancedClusterSection: false,
                    ShowAdvancedTransportSection: false,
                    ShowAdvancedStorageLeaseSection: false,
                    ShowAdvancedAutoEngineSection: false,
                    ShowAdvancedRooflineSection: false
                ),

                BasicMachineMode.MainServer => new NetworkClusterViewState(
                    MachineMode: BasicMachineMode.MainServer,
                    IsMultiNodePoolEnabled: isMultiNode,
                    ContributeHostHardware: false,
                    BasicLinkModeKey: basicLinkKey,
                    ShowMultiNodePoolSwitch: true,
                    ShowContributeHardwareToggle: false,
                    ShowNetworkLinkMode: true,
                    ShowServerPairingCard: true,
                    ShowClientPairingCard: false,
                    ShowSyncedContextCard: true,
                    ShowPeerPoolSummary: isMultiNode,
                    ShowAdvancedClusterSection: isAdvanced,
                    ShowAdvancedTransportSection: isAdvanced,
                    ShowAdvancedStorageLeaseSection: isAdvanced && isMultiNode,
                    ShowAdvancedAutoEngineSection: isAdvanced && isMultiNode,
                    ShowAdvancedRooflineSection: isAdvanced && isMultiNode
                ),

                BasicMachineMode.ClientOrHost => new NetworkClusterViewState(
                    MachineMode: BasicMachineMode.ClientOrHost,
                    IsMultiNodePoolEnabled: isMultiNode,
                    ContributeHostHardware: contribute,
                    BasicLinkModeKey: basicLinkKey,
                    ShowMultiNodePoolSwitch: false,
                    ShowContributeHardwareToggle: true,
                    ShowNetworkLinkMode: true,
                    ShowServerPairingCard: false,
                    ShowClientPairingCard: true,
                    ShowSyncedContextCard: paired,
                    ShowPeerPoolSummary: isMultiNode && paired,
                    ShowAdvancedClusterSection: isAdvanced,
                    ShowAdvancedTransportSection: isAdvanced,
                    ShowAdvancedStorageLeaseSection: isAdvanced && contribute,
                    ShowAdvancedAutoEngineSection: isAdvanced && contribute,
                    ShowAdvancedRooflineSection: isAdvanced && isMultiNode && paired
                ),

                _ => new NetworkClusterViewState(
                    MachineMode: BasicMachineMode.ThisPcOnly,
                    IsMultiNodePoolEnabled: false,
                    ContributeHostHardware: false,
                    BasicLinkModeKey: basicLinkKey,
                    ShowMultiNodePoolSwitch: false,
                    ShowContributeHardwareToggle: false,
                    ShowNetworkLinkMode: false,
                    ShowServerPairingCard: false,
                    ShowClientPairingCard: false,
                    ShowSyncedContextCard: false,
                    ShowPeerPoolSummary: false,
                    ShowAdvancedClusterSection: false,
                    ShowAdvancedTransportSection: false,
                    ShowAdvancedStorageLeaseSection: false,
                    ShowAdvancedAutoEngineSection: false,
                    ShowAdvancedRooflineSection: false
                )
            };
        }
    }
}
