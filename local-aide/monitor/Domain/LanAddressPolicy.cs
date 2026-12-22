using System;
using System.Collections.Generic;
using System.Net;
using System.Net.NetworkInformation;
using System.Net.Sockets;

namespace LocalAideMonitor.Domain;

/// <summary>
/// Strict LAN-only IPv4 address policy for Oflo.
/// Permits loopback and RFC1918 private LAN subnets (10/8, 172.16/12, 192.168/16).
/// Explicitly rejects Tailscale CGNAT (100.64.0.0/10), APIPA link-local (169.254.0.0/16),
/// multicast, and all public IPv4/IPv6 addresses.
/// </summary>
public static class LanAddressPolicy
{
    public static bool IsLoopback(IPAddress? address)
    {
        if (address == null) return false;
        if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();
        return IPAddress.IsLoopback(address);
    }

    public static bool IsTailscaleCgnat(IPAddress? address)
    {
        if (address == null) return false;
        if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();
        if (address.AddressFamily != AddressFamily.InterNetwork) return false;
        var b = address.GetAddressBytes();
        return b[0] == 100 && b[1] >= 64 && b[1] <= 127;
    }

    public static bool IsRfc1918Lan(IPAddress? address)
    {
        if (address == null) return false;
        if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();
        if (address.AddressFamily != AddressFamily.InterNetwork) return false;
        var b = address.GetAddressBytes();
        if (b[0] == 10) return true;
        if (b[0] == 172 && b[1] >= 16 && b[1] <= 31) return true;
        if (b[0] == 192 && b[1] == 168) return true;
        return false;
    }

    public static bool IsTrustedLanOrLoopback(IPAddress? address)
    {
        if (address == null) return false;
        if (address.IsIPv4MappedToIPv6) address = address.MapToIPv4();
        if (IsTailscaleCgnat(address)) return false;
        return IsLoopback(address) || IsRfc1918Lan(address);
    }

    public static bool TryValidateManualLanIp(string? raw, out string normalizedIp, out string error)
    {
        normalizedIp = "";
        error = "";
        string trimmed = (raw ?? "").Trim();
        if (string.IsNullOrEmpty(trimmed))
        {
            error = "Enter a private LAN IPv4 address (e.g. 192.168.1.20 or 10.0.0.5).";
            return false;
        }
        if (trimmed.Equals("localhost", StringComparison.OrdinalIgnoreCase))
        {
            normalizedIp = "127.0.0.1";
            return true;
        }
        if (!IPAddress.TryParse(trimmed, out var ip))
        {
            error = $"'{trimmed}' is not a valid IPv4 address.";
            return false;
        }
        if (ip.IsIPv4MappedToIPv6) ip = ip.MapToIPv4();
        if (IsTailscaleCgnat(ip))
        {
            error = $"Tailscale address '{ip}' is disabled in Oflo. Use a private LAN IPv4 address instead.";
            return false;
        }
        if (!IsTrustedLanOrLoopback(ip))
        {
            error = $"Address '{ip}' is outside private RFC1918 LAN ranges (10/8, 172.16/12, 192.168/16).";
            return false;
        }
        normalizedIp = ip.ToString();
        return true;
    }

    public static IReadOnlyList<(IPAddress Address, IPAddress Broadcast)> GetLocalRfc1918Interfaces()
    {
        var results = new List<(IPAddress, IPAddress)>();
        try
        {
            foreach (var nic in NetworkInterface.GetAllNetworkInterfaces())
            {
                if (nic.OperationalStatus != OperationalStatus.Up) continue;
                if (nic.NetworkInterfaceType == NetworkInterfaceType.Loopback
                    || nic.NetworkInterfaceType == NetworkInterfaceType.Tunnel)
                    continue;
                string desc = (nic.Description ?? "") + " " + (nic.Name ?? "");
                if (desc.Contains("Tailscale", StringComparison.OrdinalIgnoreCase)
                    || desc.Contains("WireGuard", StringComparison.OrdinalIgnoreCase)
                    || desc.Contains("ZeroTier", StringComparison.OrdinalIgnoreCase))
                    continue;

                IPInterfaceProperties props;
                try { props = nic.GetIPProperties(); }
                catch { continue; }

                foreach (var uni in props.UnicastAddresses)
                {
                    if (uni.Address.AddressFamily != AddressFamily.InterNetwork) continue;
                    if (!IsRfc1918Lan(uni.Address)) continue;
                    var mask = uni.IPv4Mask;
                    if (mask == null || mask.AddressFamily != AddressFamily.InterNetwork) continue;
                    var ipBytes = uni.Address.GetAddressBytes();
                    var maskBytes = mask.GetAddressBytes();
                    var bcastBytes = new byte[4];
                    for (int i = 0; i < 4; i++)
                        bcastBytes[i] = (byte)(ipBytes[i] | ~maskBytes[i]);
                    results.Add((uni.Address, new IPAddress(bcastBytes)));
                }
            }
        }
        catch { }
        return results;
    }
}
