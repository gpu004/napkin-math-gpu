//! Clocks, power, temperature and clock-limit reasons of the GPU running the
//! timed GEMM rounds, read through NVML. nvml-wrapper loads
//! `libnvidia-ml.so.1` at run time, the same way cudarc loads the CUDA
//! libraries, so the harness still builds on machines without a driver.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use napkin_profile::{GpuState, RoundState, Span};
use nvml_wrapper::bitmasks::device::ThrottleReasons;
use nvml_wrapper::enum_wrappers::device::{Clock, TemperatureSensor};
use nvml_wrapper::{Device, Nvml};

use crate::stats::median;

const SLEEP_BETWEEN_POLLS: Duration = Duration::from_millis(5);

/// On an H100 the energy counter moves about every 100 ms and a poll sees that
/// up to 50 ms late. Over 700 ms such a delay changes the power by at most 7%.
const SHORTEST_POWER_SPAN: Duration = Duration::from_millis(700);

/// One NVML reading.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Poll {
    at: Instant,
    sm_mhz: u32,
    mem_mhz: u32,
    temperature_c: u32,
    energy_mj: u64,
    reasons: ThrottleReasons,
}

impl Poll {
    fn read(device: &Device<'_>) -> Result<Self, String> {
        let nvml = |what: &str, e: nvml_wrapper::error::NvmlError| format!("NVML {what}: {e}");
        Ok(Self {
            sm_mhz: device
                .clock_info(Clock::SM)
                .map_err(|e| nvml("SM clock", e))?,
            mem_mhz: device
                .clock_info(Clock::Memory)
                .map_err(|e| nvml("memory clock", e))?,
            temperature_c: device
                .temperature(TemperatureSensor::Gpu)
                .map_err(|e| nvml("temperature", e))?,
            energy_mj: device
                .total_energy_consumption()
                .map_err(|e| nvml("energy counter", e))?,
            reasons: device
                .current_throttle_reasons()
                .map_err(|e| nvml("clock-limit reasons", e))?,
            at: Instant::now(),
        })
    }
}

/// Host-clock interval in which one timed round ran on the GPU.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Window {
    pub(crate) start: Instant,
    pub(crate) end: Instant,
}

/// NVML handle for the GPU the GEMM rounds run on.
pub(crate) struct Monitor {
    nvml: Nvml,
    pci_bus_id: String,
}

impl Monitor {
    /// Opens NVML for the GPU at `pci_bus_id`, e.g. `"00000000:18:00.0"`.
    /// CUDA and NVML can number GPUs differently, so the bus ID is what ties
    /// the NVML readings to the CUDA device that ran the GEMMs.
    pub(crate) fn open(pci_bus_id: String) -> Result<Self, String> {
        let nvml = Nvml::init().map_err(|e| format!("NVML init: {e}"))?;
        let monitor = Self { nvml, pci_bus_id };
        Poll::read(&monitor.device()?)?;
        Ok(monitor)
    }

    fn device(&self) -> Result<Device<'_>, String> {
        self.nvml
            .device_by_pci_bus_id(self.pci_bus_id.as_str())
            .map_err(|e| format!("NVML device {}: {e}", self.pci_bus_id))
    }

    /// Runs `work` on the calling thread, which owns the CUDA context, while a
    /// second thread polls NVML with `SLEEP_BETWEEN_POLLS` in between.
    pub(crate) fn watch<T>(&self, work: impl FnOnce() -> T) -> Result<(T, Vec<Poll>), String> {
        let device = self.device()?;
        let stop = AtomicBool::new(false);
        thread::scope(|scope| {
            let poller = scope.spawn(|| {
                let mut polls = Vec::new();
                while !stop.load(Ordering::Relaxed) {
                    polls.push(Poll::read(&device)?);
                    thread::sleep(SLEEP_BETWEEN_POLLS);
                }
                polls.push(Poll::read(&device)?);
                Ok::<_, String>(polls)
            });
            let out = work();
            stop.store(true, Ordering::Relaxed);
            let polls = poller
                .join()
                .map_err(|_| "NVML poller thread panicked".to_owned())??;
            Ok((out, polls))
        })
    }

    /// Board-level facts plus what was seen during each GEMM, keyed like
    /// `Measured::samples_ms`.
    pub(crate) fn state(
        &self,
        warmup: Duration,
        round: Duration,
        gemms: BTreeMap<String, GemmState>,
    ) -> Result<GpuState, String> {
        let device = self.device()?;
        let nvml = |what: &str, e: nvml_wrapper::error::NvmlError| format!("NVML {what}: {e}");
        let version = self
            .nvml
            .sys_nvml_version()
            .map_err(|e| nvml("version", e))?;
        let mut poll_gaps_ms = Vec::new();
        let mut rounds = BTreeMap::new();
        let mut power_w = BTreeMap::new();
        for (key, gemm) in gemms {
            poll_gaps_ms.extend(gemm.poll_gaps_ms);
            if let Some(watts) = gemm.power_w {
                power_w.insert(key.clone(), watts);
            }
            rounds.insert(key, gemm.rounds);
        }
        if poll_gaps_ms.is_empty() {
            return Err("NVML was polled fewer than twice during every GEMM".to_owned());
        }
        Ok(GpuState {
            source: format!("NVML {version} via nvml-wrapper 0.13"),
            poll_interval_ms: median(&mut poll_gaps_ms),
            max_sm_clock_mhz: device
                .max_clock_info(Clock::SM)
                .map_err(|e| nvml("max SM clock", e))?,
            max_mem_clock_mhz: device
                .max_clock_info(Clock::Memory)
                .map_err(|e| nvml("max memory clock", e))?,
            power_limit_w: f64::from(
                device
                    .enforced_power_limit()
                    .map_err(|e| nvml("power limit", e))?,
            ) / 1e3,
            warmup_ms: warmup.as_secs_f64() * 1e3,
            round_ms: round.as_secs_f64() * 1e3,
            rounds,
            power_w,
        })
    }
}

/// What NVML reported during the back-to-back timed rounds of one GEMM.
#[derive(Debug)]
pub(crate) struct GemmState {
    rounds: Vec<RoundState>,
    power_w: Option<f64>,
    poll_gaps_ms: Vec<f64>,
}

impl GemmState {
    /// Summarizes the polls that fall inside the rounds. `windows` are in the
    /// order the rounds ran.
    pub(crate) fn new(polls: &[Poll], windows: &[Window]) -> Self {
        let during_rounds: Vec<&Poll> = match (windows.first(), windows.last()) {
            (Some(first), Some(last)) => polls_between(polls, first.start, last.end),
            _ => Vec::new(),
        };
        Self {
            rounds: windows
                .iter()
                .map(|window| round_state(polls, window))
                .collect(),
            power_w: average_power(&during_rounds),
            poll_gaps_ms: during_rounds
                .windows(2)
                .map(|pair| (pair[1].at - pair[0].at).as_secs_f64() * 1e3)
                .collect(),
        }
    }
}

fn polls_between(polls: &[Poll], start: Instant, end: Instant) -> Vec<&Poll> {
    polls
        .iter()
        .filter(|poll| poll.at >= start && poll.at <= end)
        .collect()
}

fn round_state(polls: &[Poll], window: &Window) -> RoundState {
    let inside = polls_between(polls, window.start, window.end);
    let mut clock_limit_reasons = BTreeMap::new();
    for p in &inside {
        for (name, _) in p.reasons.iter_names() {
            *clock_limit_reasons
                .entry(name.to_lowercase())
                .or_insert(0_u32) += 1;
        }
    }
    RoundState {
        polls: u32::try_from(inside.len()).unwrap_or(u32::MAX),
        wall_ms: (window.end - window.start).as_secs_f64() * 1e3,
        sm_clock_mhz: span(inside.iter().map(|p| f64::from(p.sm_mhz))),
        mem_clock_mhz: span(inside.iter().map(|p| f64::from(p.mem_mhz))),
        temperature_c: span(inside.iter().map(|p| f64::from(p.temperature_c))),
        clock_limit_reasons,
    }
}

/// Average power from NVML's energy counter, between the first and the last
/// poll that saw it move, so that it spans whole counter updates only. None
/// when those polls are closer together than `SHORTEST_POWER_SPAN`, as in a
/// `--quick` run.
#[expect(
    clippy::cast_precision_loss,
    reason = "the energy delta of a few seconds in millijoules is far below 2^52"
)]
fn average_power(polls: &[&Poll]) -> Option<f64> {
    let ticks: Vec<&Poll> = polls
        .windows(2)
        .filter(|pair| pair[1].energy_mj != pair[0].energy_mj)
        .map(|pair| pair[1])
        .collect();
    let (first, last) = (ticks.first()?, ticks.last()?);
    let elapsed = last.at - first.at;
    (elapsed >= SHORTEST_POWER_SPAN && last.energy_mj > first.energy_mj)
        .then(|| (last.energy_mj - first.energy_mj) as f64 / 1e3 / elapsed.as_secs_f64())
}

fn span(values: impl Iterator<Item = f64>) -> Option<Span> {
    let mut values: Vec<f64> = values.collect();
    let min = values.iter().copied().reduce(f64::min)?;
    let max = values.iter().copied().reduce(f64::max)?;
    Some(Span {
        min,
        median: median(&mut values),
        max,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const COUNTER_UPDATE_MS: u64 = 100;
    const LOAD_W: u64 = 660;

    fn polls_of_a_steady_load(
        polled_at_ms: impl Iterator<Item = u64>,
        start: Instant,
    ) -> Vec<Poll> {
        polled_at_ms
            .map(|ms| Poll {
                at: start + Duration::from_millis(ms),
                sm_mhz: 1500,
                mem_mhz: 2619,
                temperature_c: 60,
                energy_mj: ms / COUNTER_UPDATE_MS * COUNTER_UPDATE_MS * LOAD_W,
                reasons: ThrottleReasons::SW_POWER_CAP,
            })
            .collect()
    }

    fn back_to_back_rounds(start: Instant, count: u64, round_ms: u64) -> Vec<Window> {
        (0..count)
            .map(|index| Window {
                start: start + Duration::from_millis(index * round_ms),
                end: start + Duration::from_millis((index + 1) * round_ms),
            })
            .collect()
    }

    #[test]
    fn power_of_a_steady_load_survives_a_slow_counter_and_late_polls() {
        let start = Instant::now();
        for gap_ms in [9, 13, 25, 35] {
            let polls = polls_of_a_steady_load((0..1500).step_by(gap_ms), start);
            let state = GemmState::new(&polls, &back_to_back_rounds(start, 7, 200));
            let power = state.power_w.expect("1.4 s holds many counter updates");
            let error = power / 660.0 - 1.0;
            assert!(error.abs() < 0.05, "{gap_ms} ms polls read {power} W");
        }
    }

    #[test]
    fn rounds_too_short_for_the_counter_report_no_power() {
        let start = Instant::now();
        let polls = polls_of_a_steady_load((0..200).step_by(13), start);
        let state = GemmState::new(&polls, &back_to_back_rounds(start, 7, 20));
        assert_eq!(state.power_w, None);
        assert_eq!(state.rounds.len(), 7);
    }

    #[test]
    fn poll_gaps_are_the_ones_that_happened_during_the_rounds() {
        let start = Instant::now();
        let polls = polls_of_a_steady_load((0..1500).step_by(13), start);
        let mut state = GemmState::new(&polls, &back_to_back_rounds(start, 7, 200));
        assert!((median(&mut state.poll_gaps_ms) - 13.0).abs() < 1e-9);
    }
}
