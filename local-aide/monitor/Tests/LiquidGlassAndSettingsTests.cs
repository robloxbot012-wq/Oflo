using System;
using System.IO;
using System.Threading;
using System.Windows;
using System.Windows.Controls;
using LocalAideMonitor.Domain;
using LocalAideMonitor.Models;
using LocalAideMonitor.Services;
using LocalAideMonitor.Theming;
using LocalAideMonitor.Views;
using Xunit;

namespace LocalAideMonitor.Tests;

public sealed class LiquidGlassAndSettingsTests
{
    [Fact]
    public void OptionTradeoffCatalog_CoversAllNonRecommendedOptionsAndEscalatesOnCpuOffloadRisk()
    {
        Assert.False(OptionTradeoffCatalog.ForRoutingMode(OffloadRoutingMode.Medium).ShowBanner);
        Assert.True(OptionTradeoffCatalog.ForRoutingMode(OffloadRoutingMode.Low).ShowBanner);
        Assert.True(OptionTradeoffCatalog.ForRoutingMode(OffloadRoutingMode.Aggressive).ShowBanner);

        Assert.False(OptionTradeoffCatalog.ForAutoEscalate(true).ShowBanner);
        Assert.True(OptionTradeoffCatalog.ForAutoEscalate(false).ShowBanner);

        Assert.False(OptionTradeoffCatalog.ForContextWindow(ContextWindowMode.Auto, null, 131072).ShowBanner);
        var ctxRisk = OptionTradeoffCatalog.ForContextWindow(ContextWindowMode.Manual, 131072, 131072, VramFitStatus.CpuOffloadRisk);
        Assert.True(ctxRisk.ShowBanner);
        Assert.Equal(TradeoffSeverity.Warning, ctxRisk.Severity);

        Assert.False(OptionTradeoffCatalog.ForKvCacheType("auto", "q8_0").ShowBanner);
        Assert.True(OptionTradeoffCatalog.ForKvCacheType("f16", "f16").ShowBanner);
        Assert.True(OptionTradeoffCatalog.ForKvCacheType("q4_0", "q4_0").ShowBanner);
        Assert.Equal(TradeoffSeverity.Warning, OptionTradeoffCatalog.ForKvCacheType("q8_0", "q8_0", VramFitStatus.CpuOffloadRisk).Severity);

        Assert.False(OptionTradeoffCatalog.ForSlotAllocation(SlotAllocationMode.Auto, 4).ShowBanner);
        Assert.Equal(TradeoffSeverity.Warning, OptionTradeoffCatalog.ForSlotAllocation(SlotAllocationMode.Manual, 8, VramFitStatus.CpuOffloadRisk).Severity);

        Assert.False(OptionTradeoffCatalog.ForNetworkLinkMode("auto").ShowBanner);
        Assert.True(OptionTradeoffCatalog.ForNetworkLinkMode("ethernet").ShowBanner);
        Assert.True(OptionTradeoffCatalog.ForNetworkLinkMode("mixed").ShowBanner);
        Assert.Equal(TradeoffSeverity.Caution, OptionTradeoffCatalog.ForNetworkLinkMode("wifi").Severity);

        Assert.False(OptionTradeoffCatalog.ForClusterAutoFlag("autoFastestDrive", true).ShowBanner);
        Assert.True(OptionTradeoffCatalog.ForClusterAutoFlag("autoFastestDrive", false).ShowBanner);
        Assert.True(OptionTradeoffCatalog.ForClusterAutoFlag("forcePipelinePool", true).ShowBanner);

        Assert.False(OptionTradeoffCatalog.ForServerModeLevel(ServerModeLevel.Medium, isDesktop: false).ShowBanner);
        Assert.Equal(TradeoffSeverity.Warning, OptionTradeoffCatalog.ForServerModeLevel(ServerModeLevel.Aggressive, isDesktop: false).Severity);
        Assert.True(OptionTradeoffCatalog.ForServerModeLevel(null, isDesktop: true).ShowBanner);

        Assert.False(OptionTradeoffCatalog.ForTrainingMethod(true, TrainingMethod.Sft, TrainingMethod.Sft).ShowBanner);
        Assert.True(OptionTradeoffCatalog.ForTrainingMethod(false, TrainingMethod.Grpo, TrainingMethod.Sft).ShowBanner);
    }

    [Fact]
    public void NetworkClusterViewState_AdaptsCleanlyAcrossAllThreeMachineModesAndBasicVsAdvanced()
    {
        // 1. Standalone (This PC Only) hides all network & cluster controls even in Advanced mode
        var standalone = NetworkClusterViewState.ApplyMachineMode(OfloConfig.Default, BasicMachineMode.ThisPcOnly);
        Assert.Equal(OfloRole.Standalone, standalone.Role);
        var sBasic = NetworkClusterViewState.Compute(standalone, isAdvanced: false);
        var sAdv = NetworkClusterViewState.Compute(standalone, isAdvanced: true);
        Assert.False(sBasic.ShowNetworkLinkMode);
        Assert.False(sBasic.ShowServerPairingCard);
        Assert.False(sBasic.ShowClientPairingCard);
        Assert.False(sBasic.ShowSyncedContextCard);
        Assert.False(sAdv.ShowAdvancedClusterSection);
        Assert.False(sAdv.ShowAdvancedRooflineSection);

        // 2. Main Server without Multi-Node Pool shows Basic link mode, Server pairing, and Context Window; hides peer pool & roofline
        var host = NetworkClusterViewState.ApplyMachineMode(standalone, BasicMachineMode.MainServer, multiNodePoolOverride: false);
        Assert.Equal(OfloRole.Host, host.Role);
        var hBasic = NetworkClusterViewState.Compute(host, isAdvanced: false);
        Assert.True(hBasic.ShowMultiNodePoolSwitch);
        Assert.True(hBasic.ShowNetworkLinkMode);
        Assert.True(hBasic.ShowServerPairingCard);
        Assert.True(hBasic.ShowSyncedContextCard);
        Assert.False(hBasic.ShowPeerPoolSummary);
        Assert.False(hBasic.ShowAdvancedClusterSection);
        Assert.False(hBasic.ShowAdvancedTransportSection);

        // 3. Main Server WITH Multi-Node Pool reveals peer pool in Basic and full cluster tuning + Roofline in Advanced
        var serverCluster = NetworkClusterViewState.ApplyMachineMode(host, BasicMachineMode.MainServer, multiNodePoolOverride: true);
        Assert.Equal(OfloRole.Cluster, serverCluster.Role);
        Assert.True(serverCluster.Cluster.Enabled);
        var scBasic = NetworkClusterViewState.Compute(serverCluster, isAdvanced: false);
        var scAdv = NetworkClusterViewState.Compute(serverCluster, isAdvanced: true);
        Assert.True(scBasic.ShowPeerPoolSummary);
        Assert.False(scBasic.ShowAdvancedClusterSection);
        Assert.True(scAdv.ShowAdvancedClusterSection);
        Assert.True(scAdv.ShowAdvancedTransportSection);
        Assert.True(scAdv.ShowAdvancedAutoEngineSection);
        Assert.True(scAdv.ShowAdvancedStorageLeaseSection);
        Assert.True(scAdv.ShowAdvancedRooflineSection);

        // 4. Client / Host without GPU contribution stays OfloRole.Client; paired reveals Context Window
        var client = NetworkClusterViewState.ApplyMachineMode(standalone, BasicMachineMode.ClientOrHost, contributeHardwareOverride: false);
        Assert.Equal(OfloRole.Client, client.Role);
        Assert.False(NetworkClusterViewState.Compute(client, isAdvanced: false, hasPairedHost: false).ShowSyncedContextCard);
        Assert.True(NetworkClusterViewState.Compute(client, isAdvanced: false, hasPairedHost: true).ShowSyncedContextCard);

        // 5. Client / Host WITH GPU contribution switches cleanly to OfloRole.Cluster (Host)
        var contribHost = NetworkClusterViewState.ApplyMachineMode(client, BasicMachineMode.ClientOrHost, contributeHardwareOverride: true);
        Assert.Equal(OfloRole.Cluster, contribHost.Role);
        Assert.True(contribHost.Cluster.ContributeHostHardware);
        Assert.True(NetworkClusterViewState.Compute(contribHost, isAdvanced: true, hasPairedHost: true).ShowAdvancedRooflineSection);

        // 6. Switching a Multi-Node Main Server to Client/Host must land as Client, not inherit
        //    the Cluster Server default ContributeHostHardware=true.
        var serverToClient = NetworkClusterViewState.ApplyMachineMode(serverCluster, BasicMachineMode.ClientOrHost);
        Assert.Equal(OfloRole.Client, serverToClient.Role);
        Assert.False(serverToClient.Cluster.Enabled);
        Assert.False(serverToClient.Cluster.ContributeHostHardware);

        // 7. Re-selecting Client/Host while already a contributing Cluster Host preserves Pool On.
        var stillContrib = NetworkClusterViewState.ApplyMachineMode(contribHost, BasicMachineMode.ClientOrHost);
        Assert.Equal(OfloRole.Cluster, stillContrib.Role);
        Assert.True(stillContrib.Cluster.ContributeHostHardware);
    }

    [Fact]
    public void SettingsStore_RoundTripsReduceTransparencyAndSettingsAdvancedMode()
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"oflo-settings-rt-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            var store = new SettingsStore(tempDir);
            var def = store.LoadSettings();
            Assert.False(def.ReduceTransparency);
            Assert.False(def.SettingsAdvancedMode);

            store.SaveSettings(def with { ReduceTransparency = true, SettingsAdvancedMode = true });
            var reloaded = store.LoadSettings();
            Assert.True(reloaded.ReduceTransparency);
            Assert.True(reloaded.SettingsAdvancedMode);
        }
        finally
        {
            try { Directory.Delete(tempDir, true); } catch { }
        }
    }

    [Fact]
    public void SettingsDisclosure_TogglesVisibilityOfMarkedAdvancedChildren()
    {
        Exception? failure = null;
        var thread = new Thread(() =>
        {
            try
            {
                var root = new StackPanel();
                var basicChild = new Border();
                var advChild = new Border();
                SettingsDisclosure.SetIsAdvanced(advChild, true);
                root.Children.Add(basicChild);
                root.Children.Add(advChild);

                SettingsDisclosure.SetShowAdvanced(root, false);
                Assert.Equal(Visibility.Visible, basicChild.Visibility);
                Assert.Equal(Visibility.Collapsed, advChild.Visibility);

                SettingsDisclosure.SetShowAdvanced(root, true);
                Assert.Equal(Visibility.Visible, basicChild.Visibility);
                Assert.Equal(Visibility.Visible, advChild.Visibility);

                SettingsDisclosure.SetShowAdvanced(root, false);
                Assert.Equal(Visibility.Collapsed, advChild.Visibility);
            }
            catch (Exception ex) { failure = ex; }
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.Start();
        thread.Join();
        Assert.Null(failure);
    }

    [Fact]
    public void DeletedLegacyControlsAndPanels_AreAbsentFromAssembly()
    {
        var asm = typeof(SettingsSheet).Assembly;
        Assert.Null(asm.GetType("LocalAideMonitor.Controls.PixelProgressBar"));
        Assert.Null(asm.GetType("LocalAideMonitor.Views.Settings.LocalAiTestSettingsPanel"));
        Assert.Null(asm.GetType("LocalAideMonitor.Views.Settings.ConnectSettingsPanel"));
        Assert.Null(asm.GetType("LocalAideMonitor.Views.Settings.ClusterSettingsPanel"));
    }
}
