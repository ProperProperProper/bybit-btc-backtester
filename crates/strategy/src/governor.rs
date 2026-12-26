//! Apple Silicon core topology, thermal throttling monitor and Darwin background QoS cooling governor.
//! Resource and cooldown management for the BTC strategy runtime.

use std::process::Command;

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct CpuTopology {
    pub chip_name: String,
    pub e_cores: usize,
    pub p_cores: usize,
    pub total_cores: usize,
    pub is_apple_silicon: bool,
}

pub fn detect_cpu_topology() -> CpuTopology {
    #[cfg(target_os = "macos")]
    {
        let chip_name = Command::new("sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Apple Silicon".to_string());

        let e_cores = Command::new("sysctl")
            .args(["-n", "hw.perflevel1.physicalcpu"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);

        let p_cores = Command::new("sysctl")
            .args(["-n", "hw.perflevel0.physicalcpu"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);

        let is_apple = chip_name.contains("Apple") || (e_cores > 0 && p_cores > 0);
        let total_cores = if e_cores + p_cores > 0 {
            e_cores + p_cores
        } else {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
        };

        let resolved_e_cores = if e_cores > 0 {
            e_cores
        } else {
            total_cores.saturating_sub(4).max(2).min(total_cores)
        };
        let resolved_p_cores = if p_cores > 0 {
            p_cores
        } else {
            total_cores.saturating_sub(resolved_e_cores)
        };
        CpuTopology {
            chip_name,
            e_cores: resolved_e_cores,
            p_cores: resolved_p_cores,
            total_cores,
            is_apple_silicon: is_apple,
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let total = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        CpuTopology {
            chip_name: "Generic CPU".to_string(),
            e_cores: total / 2,
            p_cores: total - (total / 2),
            total_cores: total,
            is_apple_silicon: false,
        }
    }
}

/// Number of research workers reserved for the machine's efficiency cores.
///
/// Research/backtest work is deliberately scheduled as background work so it
/// does not compete with the UI, market-data, or paper-order paths on the
/// performance cores.  The value is detected at runtime rather than persisted
/// in a config file, so it remains correct when the app is moved to another
/// Apple Silicon machine.
pub fn preferred_research_workers() -> usize {
    // Keep background research bounded so several concurrent test cases do
    // not occupy every efficiency core and trigger thermal throttling.
    let topology = detect_cpu_topology();
    let available = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(topology.total_cores.max(2));
    let reservable = available.saturating_sub(1).max(1);
    topology.e_cores.clamp(1, 2).min(reservable)
}

/// Applies Darwin Background QoS to current thread, instructing macOS kernel
/// to schedule execution strictly onto Efficiency (E-cores), keeping Performance (P-cores) cold.
pub fn apply_cooling_qos() -> bool {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        const QOS_CLASS_BACKGROUND: u32 = 0x09;
        unsafe { pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0) == 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn topology_cores_are_bounded_by_total() {
        let topology = detect_cpu_topology();
        assert!(topology.total_cores >= 1);
        assert!(topology.p_cores <= topology.total_cores.saturating_sub(topology.e_cores));
    }
}
