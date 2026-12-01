// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//! Sysfs KFD topology & idle-GPU safety discovery (zero ROCm dependencies).

use std::fs;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct KfdGpuNode {
    pub node_id: u32,
    pub gpu_id: u32,
    pub gfx_target: u32,
    pub drm_render_minor: u32,
    pub pci_bdf: String,
    pub simd_count: u32,
    pub vram_used_bytes: u64,
    pub gpu_busy_percent: u32,
}

pub fn discover_gfx1030_nodes() -> Result<Vec<KfdGpuNode>, String> {
    let nodes_dir = Path::new("/sys/class/kfd/kfd/topology/nodes");
    let entries = fs::read_dir(nodes_dir)
        .map_err(|e| format!("Failed to read {}: {e}", nodes_dir.display()))?;

    let mut nodes = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(node_id) = entry.file_name().to_string_lossy().parse::<u32>() else {
            continue;
        };
        let Ok(gpu_id_s) = fs::read_to_string(path.join("gpu_id")) else {
            continue;
        };
        let Ok(gpu_id) = gpu_id_s.trim().parse::<u32>() else {
            continue;
        };
        if gpu_id == 0 {
            continue;
        }
        let Ok(props_s) = fs::read_to_string(path.join("properties")) else {
            continue;
        };
        let mut gfx_target = 0u32;
        let mut drm_minor = 0u32;
        let mut loc_id = 0u32;
        let mut domain = 0u32;
        let mut simd_count = 0u32;
        for line in props_s.lines() {
            let mut it = line.split_whitespace();
            let (Some(k), Some(v)) = (it.next(), it.next()) else {
                continue;
            };
            let val: u32 = v.parse().unwrap_or(0);
            match k {
                "gfx_target_version" => gfx_target = val,
                "drm_render_minor" => drm_minor = val,
                "location_id" => loc_id = val,
                "domain" => domain = val,
                "simd_count" => simd_count = val,
                _ => {}
            }
        }
        let bus = (loc_id >> 8) & 0xff;
        let dev = (loc_id >> 3) & 0x1f;
        let func = loc_id & 0x7;
        let pci_bdf = format!("{domain:04x}:{bus:02x}:{dev:02x}.{func}");

        let drm_dev =
            Path::new("/sys/class/drm").join(format!("renderD{drm_minor}")).join("device");
        let vram_used_bytes = fs::read_to_string(drm_dev.join("mem_info_vram_used"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or(0);
        let gpu_busy_percent = fs::read_to_string(drm_dev.join("gpu_busy_percent"))
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0);

        if gfx_target == 100300 {
            nodes.push(KfdGpuNode {
                node_id,
                gpu_id,
                gfx_target,
                drm_render_minor: drm_minor,
                pci_bdf,
                simd_count,
                vram_used_bytes,
                gpu_busy_percent,
            });
        }
    }
    nodes.sort_by_key(|n| n.node_id);
    Ok(nodes)
}

pub fn pick_idle_gpu(target_bdf: Option<&str>) -> Result<KfdGpuNode, String> {
    let nodes = discover_gfx1030_nodes()?;
    if nodes.is_empty() {
        return Err("No gfx1030 KFD nodes found".to_string());
    }
    let chosen = if let Some(bdf) = target_bdf.filter(|s| !s.is_empty()) {
        nodes
            .into_iter()
            .find(|n| n.pci_bdf.eq_ignore_ascii_case(bdf))
            .ok_or_else(|| format!("KFD node for BDF {bdf} not found"))?
    } else {
        // Prefer an idle non-slot-0 node (e.g. d2 / node 2) first.
        nodes
            .iter()
            .filter(|n| n.vram_used_bytes < 500 * 1024 * 1024 && n.gpu_busy_percent == 0)
            .min_by_key(|n| if n.node_id == 1 { 100 } else { n.node_id })
            .cloned()
            .ok_or_else(|| "All gfx1030 GPUs are busy (>500 MiB or active)".to_string())?
    };

    if chosen.vram_used_bytes >= 500 * 1024 * 1024 || chosen.gpu_busy_percent > 0 {
        return Err(format!(
            "Refusing to open busy GPU {} (vram_used={} MiB, busy={}%)",
            chosen.pci_bdf,
            chosen.vram_used_bytes / (1024 * 1024),
            chosen.gpu_busy_percent
        ));
    }
    Ok(chosen)
}
