"""Unit tests for fastest-connectivity link classification and endpoint ranking."""

from __future__ import annotations

from oflo_train.control.client import rank_endpoints
from oflo_train.schemas import AdvertisedEndpoint
from oflo_train.security import classify_link_class, is_container_bridge_nic


def test_virtual_and_wsl_nested_paren_nics_are_excluded() -> None:
    assert is_container_bridge_nic("vEthernet (WSL (Hyper-V firewall))")
    assert is_container_bridge_nic("Loopback Pseudo-Interface 1")
    assert is_container_bridge_nic("Tailscale")
    assert is_container_bridge_nic("Bluetooth Network Connection")
    assert not is_container_bridge_nic("Ethernet")
    assert not is_container_bridge_nic("Wi-Fi")


def test_classify_link_class_recognizes_ics_and_apipa_direct_ethernet() -> None:
    assert classify_link_class("192.168.137.1", nic_name="Ethernet", link_speed_mbps=1000.0) == "direct_ethernet"
    assert classify_link_class("192.168.137.2", nic_name="Ethernet", link_speed_mbps=2500.0) == "direct_ethernet"
    assert classify_link_class("169.254.10.2", nic_name="Ethernet", link_speed_mbps=1000.0) == "direct_ethernet"
    assert classify_link_class("192.168.1.20", nic_name="Ethernet", link_speed_mbps=1000.0) == "lan_ethernet"
    assert classify_link_class("192.168.1.20", nic_name="Ethernet", link_speed_mbps=2500.0) == "direct_ethernet"
    assert classify_link_class("192.168.137.2", nic_name="Wi-Fi", link_speed_mbps=2400.0) == "wifi"
    assert classify_link_class("192.168.1.28", nic_name="Wi-Fi", link_speed_mbps=2400.0) == "wifi"


def test_order_endpoints_ranks_direct_ethernet_ahead_of_switch_and_wifi() -> None:
    eps = [
        AdvertisedEndpoint(ip="192.168.1.29", port=29500, link_class="wifi", nic_name="Wi-Fi", link_speed_mbps=2400.0),
        AdvertisedEndpoint(ip="192.168.1.50", port=29500, link_class="lan_ethernet", nic_name="Ethernet 2", link_speed_mbps=1000.0),
        AdvertisedEndpoint(ip="192.168.137.1", port=29500, link_class="direct_ethernet", nic_name="Ethernet", link_speed_mbps=1000.0),
    ]
    ordered = rank_endpoints(eps)
    assert [e.ip for e in ordered] == ["192.168.137.1", "192.168.1.50", "192.168.1.29"]
