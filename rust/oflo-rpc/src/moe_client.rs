//! Compact binary wire codecs and low-latency blocking TCP client for Remote GDDR7 MoE Expert
//! Offload (`OpKind::StoreExpert` & `OpKind::ExecMoeExperts`) over OFRP v2.
//!
//! Designed for zero-overhead invocation from synchronous MoE forward passes (`MlaGpuRuntime`)
//! with `TCP_NODELAY`, bounded connect/read timeouts, and fail-open local fallback.

use crate::protocol::{OpKind, ProtocolError, RpcStageFrameHeader, OFRP_HEADER_BYTES};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

pub const STORE_EXPERT_HEADER_BYTES: usize = 32;
pub const STORE_EXPERT_RESP_BYTES: usize = 16;
pub const EXEC_MOE_HEADER_BYTES: usize = 20;

pub const STORE_STATUS_OK: u32 = 0;
pub const STORE_STATUS_BUDGET_FULL: u32 = 1;
pub const STORE_STATUS_UNSUPPORTED: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreExpertMeta {
    pub layer_idx: u16,
    pub expert_id: u16,
    pub d_emb: u32,
    pub ed: u32,
    pub gate_quant: u8,
    pub up_quant: u8,
    pub down_quant: u8,
    pub gate_layout: u8,
    pub up_layout: u8,
    pub down_layout: u8,
    pub iq_flags: u16,
    pub gate_len: u32,
    pub up_len: u32,
    pub down_len: u32,
}

pub type DecodedStoreExpert<'a> = (StoreExpertMeta, &'a [u8], &'a [u8], &'a [u8]);

impl StoreExpertMeta {
    pub fn encode_into(&self, dst: &mut Vec<u8>) {
        dst.extend_from_slice(&self.layer_idx.to_le_bytes());
        dst.extend_from_slice(&self.expert_id.to_le_bytes());
        dst.extend_from_slice(&self.d_emb.to_le_bytes());
        dst.extend_from_slice(&self.ed.to_le_bytes());
        dst.push(self.gate_quant);
        dst.push(self.up_quant);
        dst.push(self.down_quant);
        dst.push(self.gate_layout);
        dst.push(self.up_layout);
        dst.push(self.down_layout);
        dst.extend_from_slice(&self.iq_flags.to_le_bytes());
        dst.extend_from_slice(&self.gate_len.to_le_bytes());
        dst.extend_from_slice(&self.up_len.to_le_bytes());
        dst.extend_from_slice(&self.down_len.to_le_bytes());
    }

    pub fn decode_with_slices(payload: &[u8]) -> Result<DecodedStoreExpert<'_>, ProtocolError> {
        if payload.len() < STORE_EXPERT_HEADER_BYTES {
            return Err(ProtocolError::InvalidPayload(format!(
                "StoreExpert payload too short ({} < {STORE_EXPERT_HEADER_BYTES})",
                payload.len()
            )));
        }
        let layer_idx = u16::from_le_bytes([payload[0], payload[1]]);
        let expert_id = u16::from_le_bytes([payload[2], payload[3]]);
        let d_emb = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
        let ed = u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
        let gate_quant = payload[12];
        let up_quant = payload[13];
        let down_quant = payload[14];
        let gate_layout = payload[15];
        let up_layout = payload[16];
        let down_layout = payload[17];
        let iq_flags = u16::from_le_bytes([payload[18], payload[19]]);
        let gate_len = u32::from_le_bytes([payload[20], payload[21], payload[22], payload[23]]);
        let up_len = u32::from_le_bytes([payload[24], payload[25], payload[26], payload[27]]);
        let down_len = u32::from_le_bytes([payload[28], payload[29], payload[30], payload[31]]);

        let g_end = STORE_EXPERT_HEADER_BYTES
            .checked_add(gate_len as usize)
            .ok_or_else(|| ProtocolError::InvalidPayload("StoreExpert gate_len overflow".into()))?;
        let u_end = g_end
            .checked_add(up_len as usize)
            .ok_or_else(|| ProtocolError::InvalidPayload("StoreExpert up_len overflow".into()))?;
        let d_end = u_end
            .checked_add(down_len as usize)
            .ok_or_else(|| ProtocolError::InvalidPayload("StoreExpert down_len overflow".into()))?;
        if payload.len() < d_end {
            return Err(ProtocolError::InvalidPayload(format!(
                "StoreExpert truncated payload: have {} need {d_end}",
                payload.len()
            )));
        }
        let meta = Self {
            layer_idx,
            expert_id,
            d_emb,
            ed,
            gate_quant,
            up_quant,
            down_quant,
            gate_layout,
            up_layout,
            down_layout,
            iq_flags,
            gate_len,
            up_len,
            down_len,
        };
        Ok((
            meta,
            &payload[STORE_EXPERT_HEADER_BYTES..g_end],
            &payload[g_end..u_end],
            &payload[u_end..d_end],
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StoreExpertResponse {
    pub status: u32,
    pub resident_experts: u32,
    pub vram_used_mb: u32,
    pub vram_free_mb: u32,
}

impl StoreExpertResponse {
    pub fn encode_into(&self, dst: &mut Vec<u8>) {
        dst.clear();
        dst.reserve(STORE_EXPERT_RESP_BYTES);
        dst.extend_from_slice(&self.status.to_le_bytes());
        dst.extend_from_slice(&self.resident_experts.to_le_bytes());
        dst.extend_from_slice(&self.vram_used_mb.to_le_bytes());
        dst.extend_from_slice(&self.vram_free_mb.to_le_bytes());
    }

    pub fn decode(payload: &[u8]) -> Result<Self, ProtocolError> {
        if payload.len() < STORE_EXPERT_RESP_BYTES {
            return Err(ProtocolError::InvalidPayload(format!(
                "StoreExpert response too short ({} < {STORE_EXPERT_RESP_BYTES})",
                payload.len()
            )));
        }
        Ok(Self {
            status: u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]),
            resident_experts: u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]),
            vram_used_mb: u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]),
            vram_free_mb: u32::from_le_bytes([payload[12], payload[13], payload[14], payload[15]]),
        })
    }
}

#[derive(Debug, Clone)]
pub struct ExecMoeExpertsHeader {
    pub layer_idx: u16,
    pub d_emb: u32,
    pub ed: u32,
    pub act_kind: u8,
    pub swiglu_clamp: Option<f32>,
    pub experts: Vec<(u16, f32)>,
}

#[allow(clippy::too_many_arguments)]
pub fn encode_exec_moe_request(
    layer_idx: u16,
    d_emb: u32,
    ed: u32,
    act_kind: u8,
    swiglu_clamp: Option<f32>,
    experts: &[(u16, f32)],
    x_normed: &[f32],
    dst: &mut Vec<u8>,
) {
    dst.clear();
    let n = experts.len().min(64) as u16;
    dst.reserve(EXEC_MOE_HEADER_BYTES + (n as usize) * 8 + x_normed.len() * 4);
    dst.extend_from_slice(&layer_idx.to_le_bytes());
    dst.extend_from_slice(&n.to_le_bytes());
    dst.extend_from_slice(&d_emb.to_le_bytes());
    dst.extend_from_slice(&ed.to_le_bytes());
    dst.push(act_kind);
    dst.push(u8::from(swiglu_clamp.is_some()));
    dst.push(0);
    dst.push(0);
    dst.extend_from_slice(&swiglu_clamp.unwrap_or(0.0).to_le_bytes());
    for &(eid, scale) in experts.iter().take(n as usize) {
        dst.extend_from_slice(&eid.to_le_bytes());
        dst.extend_from_slice(&0u16.to_le_bytes());
        dst.extend_from_slice(&scale.to_le_bytes());
    }
    for &v in x_normed {
        dst.extend_from_slice(&v.to_le_bytes());
    }
}

pub fn decode_exec_moe_request(payload: &[u8]) -> Result<(ExecMoeExpertsHeader, Vec<f32>), ProtocolError> {
    if payload.len() < EXEC_MOE_HEADER_BYTES {
        return Err(ProtocolError::InvalidPayload(format!(
            "ExecMoeExperts payload too short ({} < {EXEC_MOE_HEADER_BYTES})",
            payload.len()
        )));
    }
    let layer_idx = u16::from_le_bytes([payload[0], payload[1]]);
    let n = u16::from_le_bytes([payload[2], payload[3]]) as usize;
    if n > 64 {
        return Err(ProtocolError::InvalidPayload(format!(
            "ExecMoeExperts n_experts={n} exceeds max 64"
        )));
    }
    let d_emb = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let ed = u32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
    let act_kind = payload[12];
    let has_clamp = payload[13] != 0;
    let clamp_val = f32::from_le_bytes([payload[16], payload[17], payload[18], payload[19]]);
    let swiglu_clamp = if has_clamp { Some(clamp_val) } else { None };

    let exp_end = EXEC_MOE_HEADER_BYTES + n * 8;
    let x_bytes = (d_emb as usize)
        .checked_mul(4)
        .ok_or_else(|| ProtocolError::InvalidPayload("ExecMoeExperts d_emb overflow".into()))?;
    let total_need = exp_end
        .checked_add(x_bytes)
        .ok_or_else(|| ProtocolError::InvalidPayload("ExecMoeExperts payload overflow".into()))?;
    if payload.len() < total_need {
        return Err(ProtocolError::InvalidPayload(format!(
            "ExecMoeExperts truncated: have {} need {total_need}",
            payload.len()
        )));
    }

    let mut experts = Vec::with_capacity(n);
    for i in 0..n {
        let off = EXEC_MOE_HEADER_BYTES + i * 8;
        let eid = u16::from_le_bytes([payload[off], payload[off + 1]]);
        let scale = f32::from_le_bytes([
            payload[off + 4],
            payload[off + 5],
            payload[off + 6],
            payload[off + 7],
        ]);
        experts.push((eid, scale));
    }
    let mut x_normed = Vec::with_capacity(d_emb as usize);
    for i in 0..(d_emb as usize) {
        let off = exp_end + i * 4;
        x_normed.push(f32::from_le_bytes([
            payload[off],
            payload[off + 1],
            payload[off + 2],
            payload[off + 3],
        ]));
    }
    Ok((
        ExecMoeExpertsHeader {
            layer_idx,
            d_emb,
            ed,
            act_kind,
            swiglu_clamp,
            experts,
        },
        x_normed,
    ))
}

/// Low-latency persistent blocking TCP client for Remote GDDR7 MoE Expert operations.
pub struct RemoteMoePeerClient {
    addr: SocketAddr,
    cluster_epoch: u64,
    stream: Option<TcpStream>,
    tx_buf: Vec<u8>,
    rx_buf: Vec<u8>,
}

impl RemoteMoePeerClient {
    pub fn new(addr: SocketAddr, cluster_epoch: u64) -> Self {
        Self {
            addr,
            cluster_epoch,
            stream: None,
            tx_buf: Vec::with_capacity(64 * 1024),
            rx_buf: Vec::with_capacity(64 * 1024),
        }
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    fn ensure_connected(&mut self, read_timeout: Duration) -> Result<(), String> {
        if self.stream.is_none() {
            let s = TcpStream::connect_timeout(&self.addr, Duration::from_millis(400))
                .map_err(|e| format!("connect {}: {e}", self.addr))?;
            let _ = s.set_nodelay(true);
            let _ = s.set_write_timeout(Some(Duration::from_secs(3)));
            self.stream = Some(s);
        }
        let s = self.stream.as_mut().unwrap();
        let _ = s.set_read_timeout(Some(read_timeout));
        Ok(())
    }

    pub fn disconnect(&mut self) {
        self.stream = None;
    }

    fn round_trip(
        &mut self,
        op: OpKind,
        read_timeout: Duration,
    ) -> Result<RpcStageFrameHeader, String> {
        let mut hdr = RpcStageFrameHeader::new(op, self.cluster_epoch);
        hdr.payload_bytes = self.tx_buf.len() as u32;
        let hdr_bytes = hdr.encode();

        self.ensure_connected(read_timeout)?;
        let send_res = {
            let stream = self.stream.as_mut().unwrap();
            stream
                .write_all(&hdr_bytes)
                .and_then(|_| stream.write_all(&self.tx_buf))
                .and_then(|_| stream.flush())
        };
        if let Err(e) = send_res {
            self.stream = None;
            return Err(format!("tx {} failed: {e}", self.addr));
        }

        let mut resp_hdr_raw = [0u8; OFRP_HEADER_BYTES];
        let recv_res = {
            let stream = self.stream.as_mut().unwrap();
            stream.read_exact(&mut resp_hdr_raw)
        };
        if let Err(e) = recv_res {
            self.stream = None;
            return Err(format!("rx hdr {} failed: {e}", self.addr));
        }
        let resp_hdr = RpcStageFrameHeader::decode(&resp_hdr_raw)
            .map_err(|e| format!("decode hdr {}: {e}", self.addr))?;
        let plen = resp_hdr.payload_bytes as usize;
        self.rx_buf.resize(plen, 0);
        if plen > 0 {
            let body_res = self.stream.as_mut().unwrap().read_exact(&mut self.rx_buf);
            if let Err(e) = body_res {
                self.stream = None;
                return Err(format!("rx payload {} failed: {e}", self.addr));
            }
        }
        if resp_hdr.op_kind == OpKind::ResponseErr {
            let msg = String::from_utf8_lossy(&self.rx_buf).into_owned();
            return Err(format!("peer {} returned error: {msg}", self.addr));
        }
        Ok(resp_hdr)
    }

    /// Uploads a single quantized MoE expert triple into the remote peer's GDDR7 VRAM cache.
    pub fn store_expert(
        &mut self,
        meta: &StoreExpertMeta,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
    ) -> Result<StoreExpertResponse, String> {
        self.tx_buf.clear();
        self.tx_buf
            .reserve(STORE_EXPERT_HEADER_BYTES + gate.len() + up.len() + down.len());
        meta.encode_into(&mut self.tx_buf);
        self.tx_buf.extend_from_slice(gate);
        self.tx_buf.extend_from_slice(up);
        self.tx_buf.extend_from_slice(down);
        let _ = self.round_trip(OpKind::StoreExpert, Duration::from_secs(3))?;
        StoreExpertResponse::decode(&self.rx_buf).map_err(|e| e.to_string())
    }

    /// Executes 1..=64 remote-resident MoE experts on the peer's GPU for one input vector `x_normed`.
    /// Returns `(executed_mask, flat_outputs_f32)` where `flat_outputs_f32` contains
    /// `executed_mask.count_ones() * d_emb` floats in ascending requested-expert order.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_moe_experts(
        &mut self,
        layer_idx: u16,
        d_emb: u32,
        ed: u32,
        act_kind: u8,
        swiglu_clamp: Option<f32>,
        experts: &[(u16, f32)],
        x_normed: &[f32],
    ) -> Result<(u64, Vec<f32>), String> {
        encode_exec_moe_request(
            layer_idx,
            d_emb,
            ed,
            act_kind,
            swiglu_clamp,
            experts,
            x_normed,
            &mut self.tx_buf,
        );
        let _ = self.round_trip(OpKind::ExecMoeExperts, Duration::from_millis(350))?;
        if self.rx_buf.len() < 8 {
            return Err("ExecMoeExperts response shorter than 8 bytes".into());
        }
        let mask = u64::from_le_bytes(self.rx_buf[0..8].try_into().unwrap());
        let n_exec = mask.count_ones() as usize;
        let expected_bytes = 8 + n_exec * (d_emb as usize) * 4;
        if self.rx_buf.len() < expected_bytes {
            return Err(format!(
                "ExecMoeExperts truncated outputs: have {} need {expected_bytes}",
                self.rx_buf.len()
            ));
        }
        let mut out = Vec::with_capacity(n_exec * (d_emb as usize));
        for i in 0..(n_exec * (d_emb as usize)) {
            let off = 8 + i * 4;
            out.push(f32::from_le_bytes([
                self.rx_buf[off],
                self.rx_buf[off + 1],
                self.rx_buf[off + 2],
                self.rx_buf[off + 3],
            ]));
        }
        Ok((mask, out))
    }
}
