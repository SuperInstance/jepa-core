//! # jepa-core
//!
//! Pluggable JEPA predictor trait with three strategies:
//! - [`WeightedMovingAverage`] — windowed weighted average with learned weights
//! - [`ExponentialMovingAverage`] — O(1) exponential smoothing with adaptive alpha
//! - [`InverseErrorReinforcement`] — event-type-aware weighted prediction

/// A JEPA predictor learns to weight prior readings and predict future ones.
pub trait JepaPredictor: Clone {
    /// Record a reading at the given tick.
    fn read(&mut self, tick: u64, value: f64);

    /// Predict the next reading based on weighted history.
    fn predict(&self) -> f64;

    /// How surprising is the actual value given the prediction?
    fn surprise(&self, actual: f64) -> f64 {
        (self.predict() - actual).abs()
    }

    /// Update internal weights based on prediction error.
    fn learn(&mut self, actual: f64);

    /// How many readings are stored?
    fn len(&self) -> usize;

    /// Is the predictor empty?
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Clear all readings.
    fn reset(&mut self);
}

// ---------------------------------------------------------------------------
// WeightedMovingAverage
// ---------------------------------------------------------------------------

/// Windowed weighted moving average with learned weights.
///
/// Stores up to `window_size` (tick, value) pairs. Weights are reinforced
/// toward readings that were close to actual outcomes and then normalized.
#[derive(Debug, Clone)]
pub struct WeightedMovingAverage {
    entries: Vec<(u64, f64)>,
    weights: Vec<f64>,
    window_size: usize,
}

impl WeightedMovingAverage {
    pub fn new(window_size: usize) -> Self {
        assert!(window_size > 0, "window_size must be > 0");
        Self {
            entries: Vec::new(),
            weights: Vec::new(),
            window_size,
        }
    }

    fn trim(&mut self) {
        while self.entries.len() > self.window_size {
            self.entries.remove(0);
            self.weights.remove(0);
        }
    }
}

impl JepaPredictor for WeightedMovingAverage {
    fn read(&mut self, tick: u64, value: f64) {
        self.entries.push((tick, value));
        self.weights.push(1.0);
        self.trim();
    }

    fn predict(&self) -> f64 {
        if self.entries.is_empty() {
            return 0.0;
        }
        let total_w: f64 = self.weights.iter().sum();
        if total_w == 0.0 {
            return 0.0;
        }
        self.weights
            .iter()
            .zip(self.entries.iter())
            .map(|(w, (_, v))| w * v)
            .sum::<f64>()
            / total_w
    }

    fn learn(&mut self, actual: f64) {
        if self.entries.is_empty() {
            return;
        }
        let pred = self.predict();
        // Reinforce weights: closer readings get higher weight
        let max_w = self.weights.iter().cloned().fold(0.0_f64, f64::max).max(1.0);
        for w in &mut self.weights {
            let err = (actual - pred).abs();
            let this_err = (*w / max_w) * err;
            // Inverse error: closer to actual → higher reinforcement
            let proximity = 1.0 / (1.0 + this_err);
            *w = *w * 0.9 + proximity;
        }
        // Normalize weights
        let total: f64 = self.weights.iter().sum();
        if total > 0.0 {
            for w in &mut self.weights {
                *w /= total;
            }
            // Scale back to [0, 1] range
            let n = self.weights.len() as f64;
            for w in &mut self.weights {
                *w *= n;
            }
        }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn reset(&mut self) {
        self.entries.clear();
        self.weights.clear();
    }
}

// ---------------------------------------------------------------------------
// ExponentialMovingAverage
// ---------------------------------------------------------------------------

/// Exponential moving average with adaptive alpha.
///
/// O(1) memory: stores only alpha, last value, and last prediction.
#[derive(Debug, Clone)]
pub struct ExponentialMovingAverage {
    alpha: f64,
    last_value: Option<f64>,
    last_prediction: f64,
}

impl ExponentialMovingAverage {
    pub fn new(alpha: f64) -> Self {
        assert!(
            (0.0..=1.0).contains(&alpha),
            "alpha must be in [0.0, 1.0]"
        );
        Self {
            alpha,
            last_value: None,
            last_prediction: 0.0,
        }
    }
}

impl JepaPredictor for ExponentialMovingAverage {
    fn read(&mut self, _tick: u64, value: f64) {
        self.last_value = Some(value);
    }

    fn predict(&self) -> f64 {
        match self.last_value {
            Some(v) => self.alpha * v + (1.0 - self.alpha) * self.last_prediction,
            None => 0.0,
        }
    }

    fn learn(&mut self, actual: f64) {
        if self.last_value.is_none() {
            return;
        }
        let pred = self.predict();
        let error = (actual - pred).abs();
        // Adjust alpha: increase if error is large (more responsive),
        // decrease if error is small (more stable)
        let adjustment = 0.01 * error;
        self.alpha = (self.alpha + adjustment).clamp(0.01, 0.99);
        self.last_prediction = pred;
    }

    fn len(&self) -> usize {
        if self.last_value.is_some() { 1 } else { 0 }
    }

    fn reset(&mut self) {
        self.last_value = None;
        self.last_prediction = 0.0;
    }
}

// ---------------------------------------------------------------------------
// InverseErrorReinforcement
// ---------------------------------------------------------------------------

/// Inverse-error reinforcement predictor with event-type awareness.
///
/// Readings carry an event type. Weights are reinforced using inverse-error
/// scoring — readings closer to the actual outcome get higher weight.
/// Per-event-type weight tracking enables "personality" development.
#[derive(Debug, Clone)]
pub struct InverseErrorReinforcement {
    entries: Vec<Reading>,
    weights: Vec<f64>,
    event_type_weights: std::collections::HashMap<u32, f64>,
    window_size: usize,
}

#[derive(Debug, Clone)]
struct Reading {
    tick: u64,
    value: f64,
    event_type: u32,
}

impl InverseErrorReinforcement {
    pub fn new(window_size: usize) -> Self {
        assert!(window_size > 0, "window_size must be > 0");
        Self {
            entries: Vec::new(),
            weights: Vec::new(),
            event_type_weights: std::collections::HashMap::new(),
            window_size,
        }
    }

    pub fn read_with_event(&mut self, tick: u64, value: f64, event_type: u32) {
        self.entries.push(Reading { tick, value, event_type });
        let et_weight = self.event_type_weights.get(&event_type).copied().unwrap_or(1.0);
        self.weights.push(et_weight);
        self.trim();
    }

    fn dominant_event_type(&self) -> Option<u32> {
        if self.entries.is_empty() {
            return None;
        }
        let mut counts = std::collections::HashMap::new();
        for r in &self.entries {
            *counts.entry(r.event_type).or_insert(0usize) += 1;
        }
        counts.into_iter().max_by_key(|&(_, c)| c).map(|(et, _)| et)
    }

    fn trim(&mut self) {
        while self.entries.len() > self.window_size {
            self.entries.remove(0);
            self.weights.remove(0);
        }
    }
}

impl JepaPredictor for InverseErrorReinforcement {
    fn read(&mut self, tick: u64, value: f64) {
        self.read_with_event(tick, value, 0);
    }

    fn predict(&self) -> f64 {
        if self.entries.is_empty() {
            return 0.0;
        }
        let dominant = self.dominant_event_type();
        let mut total_w = 0.0;
        let mut weighted_sum = 0.0;
        for (i, r) in self.entries.iter().enumerate() {
            let mut w = self.weights[i];
            // Boost weight for entries matching dominant event type
            if dominant.map_or(false, |d| r.event_type == d) {
                w *= 1.5;
            }
            weighted_sum += w * r.value;
            total_w += w;
        }
        if total_w == 0.0 {
            0.0
        } else {
            weighted_sum / total_w
        }
    }

    fn learn(&mut self, actual: f64) {
        if self.entries.is_empty() {
            return;
        }
        // Inverse error scoring: closer readings get higher weight
        let _pred = self.predict();
        for (i, r) in self.entries.iter().enumerate() {
            let err = (actual - r.value).abs();
            let score = 1.0 / (1.0 + err);
            self.weights[i] = self.weights[i] * 0.9 + score;
        }
        // Update per-event-type weights
        for r in &self.entries {
            let err = (actual - r.value).abs();
            let score = 1.0 / (1.0 + err);
            let entry = self.event_type_weights.entry(r.event_type).or_insert(1.0);
            *entry = *entry * 0.9 + score;
        }
    }

    fn len(&self) -> usize {
        self.entries.len()
    }

    fn reset(&mut self) {
        self.entries.clear();
        self.weights.clear();
        self.event_type_weights.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Helper to drive read-learn cycles
    fn feed<P: JepaPredictor>(p: &mut P, tick: u64, value: f64) {
        p.read(tick, value);
        let predicted = p.predict();
        let _ = predicted; // predict before learn
        p.learn(value);
    }

    // --- WeightedMovingAverage tests ---

    #[test]
    fn wma_predicts_after_reads() {
        let mut wma = WeightedMovingAverage::new(5);
        wma.read(1, 10.0);
        wma.read(2, 20.0);
        wma.read(3, 30.0);
        let pred = wma.predict();
        assert!(pred > 0.0, "should predict a positive value after reads");
    }

    #[test]
    fn wma_surprise_is_absolute_diff() {
        let mut wma = WeightedMovingAverage::new(5);
        wma.read(1, 10.0);
        let pred = wma.predict();
        let actual = 15.0;
        assert_eq!(wma.surprise(actual), (pred - actual).abs());
    }

    #[test]
    fn wma_weights_converge() {
        let mut wma = WeightedMovingAverage::new(5);
        // Feed constant value — weights should stabilize
        for i in 0..20 {
            feed(&mut wma, i, 42.0);
        }
        let pred = wma.predict();
        assert!((pred - 42.0).abs() < 1.0, "should converge toward 42.0, got {pred}");
    }

    #[test]
    fn wma_trims_to_window() {
        let mut wma = WeightedMovingAverage::new(3);
        for i in 0..10 {
            wma.read(i, i as f64);
        }
        assert_eq!(wma.len(), 3);
    }

    #[test]
    fn wma_window_1_is_last_reading() {
        let mut wma = WeightedMovingAverage::new(1);
        wma.read(1, 10.0);
        wma.read(2, 20.0);
        assert!((wma.predict() - 20.0).abs() < 1e-9);
    }

    #[test]
    fn wma_large_window_smooths() {
        let mut wma = WeightedMovingAverage::new(100);
        for i in 0..50 {
            wma.read(i, 100.0);
        }
        // Add a spike
        wma.read(50, 1000.0);
        let pred = wma.predict();
        assert!(pred < 200.0, "large window should smooth the spike, got {pred}");
    }

    // --- ExponentialMovingAverage tests ---

    #[test]
    fn ema_basic_prediction() {
        let mut ema = ExponentialMovingAverage::new(0.5);
        ema.read(1, 10.0);
        let pred = ema.predict();
        // alpha * 10.0 + (1-alpha) * 0.0 = 5.0
        assert!((pred - 5.0).abs() < 1e-9, "got {pred}");
    }

    #[test]
    fn ema_learns_alpha() {
        let mut ema = ExponentialMovingAverage::new(0.5);
        ema.read(1, 10.0);
        ema.learn(10.0);
        // Alpha should have changed
        assert_ne!(ema.alpha, 0.5);
    }

    #[test]
    fn ema_o1_memory() {
        let mut ema = ExponentialMovingAverage::new(0.5);
        for i in 0..1000 {
            ema.read(i, i as f64);
        }
        assert_eq!(ema.len(), 1, "EMA should always report len=1 with data");
    }

    #[test]
    fn ema_adapts_to_step_change() {
        let mut ema = ExponentialMovingAverage::new(0.3);
        // Steady state at 10
        for i in 0..20 {
            feed(&mut ema, i, 10.0);
        }
        // Step to 100
        for i in 20..40 {
            feed(&mut ema, i, 100.0);
        }
        let pred = ema.predict();
        assert!(pred > 50.0, "should have adapted toward 100, got {pred}");
    }

    #[test]
    fn ema_adapts_to_ramp() {
        let mut ema = ExponentialMovingAverage::new(0.5);
        for i in 0..50 {
            feed(&mut ema, i, i as f64);
        }
        let pred = ema.predict();
        assert!(pred > 40.0, "should track ramp, got {pred}");
    }

    // --- InverseErrorReinforcement tests ---

    #[test]
    fn ier_basic_prediction() {
        let mut ier = InverseErrorReinforcement::new(5);
        ier.read(1, 10.0);
        ier.read(2, 20.0);
        let pred = ier.predict();
        assert!(pred > 0.0);
    }

    #[test]
    fn ier_weights_close_readings_higher() {
        let mut ier = InverseErrorReinforcement::new(10);
        // Read a cluster around 10
        for i in 0..5 {
            ier.read(i, 10.0 + i as f64);
        }
        // Learn that actual is 10
        ier.learn(10.0);
        // The reading closest to 10 (value=10.0 at i=0) should have highest weight
        let max_weight = ier.weights.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        assert_eq!(ier.weights[0], max_weight);
    }

    #[test]
    fn ier_different_event_types() {
        let mut ier = InverseErrorReinforcement::new(10);
        ier.read_with_event(1, 10.0, 1);
        ier.read_with_event(2, 100.0, 2);
        // Both should be stored
        assert_eq!(ier.len(), 2);
    }

    #[test]
    fn ier_develops_personality() {
        let mut ier = InverseErrorReinforcement::new(10);
        // Feed many type-1 events around 10
        for i in 0..20 {
            ier.read_with_event(i, 10.0, 1);
            ier.learn(10.0);
        }
        // Add one type-2 event at 100
        ier.read_with_event(20, 100.0, 2);
        // Type 1 should have higher event weight
        let w1 = ier.event_type_weights.get(&1).copied().unwrap_or(1.0);
        let w2 = ier.event_type_weights.get(&2).copied().unwrap_or(1.0);
        assert!(w1 > w2, "type-1 should dominate: w1={w1}, w2={w2}");
    }

    // --- Cross-strategy tests ---

    #[test]
    fn all_handle_empty_state() {
        let wma = WeightedMovingAverage::new(5);
        let ema = ExponentialMovingAverage::new(0.5);
        let ier = InverseErrorReinforcement::new(5);

        assert!(wma.is_empty());
        assert!(ema.is_empty());
        assert!(ier.is_empty());

        assert_eq!(wma.predict(), 0.0);
        assert_eq!(ema.predict(), 0.0);
        assert_eq!(ier.predict(), 0.0);
    }

    #[test]
    fn all_handle_single_reading() {
        let mut wma = WeightedMovingAverage::new(5);
        let mut ema = ExponentialMovingAverage::new(0.5);
        let mut ier = InverseErrorReinforcement::new(5);

        wma.read(1, 42.0);
        ema.read(1, 42.0);
        ier.read(1, 42.0);

        assert_eq!(wma.len(), 1);
        assert_eq!(ema.len(), 1);
        assert_eq!(ier.len(), 1);
    }

    #[test]
    fn all_deterministic() {
        let data: Vec<(u64, f64)> = (0..10).map(|i| (i, i as f64 * 2.0)).collect();

        let run = || -> (f64, f64, f64) {
            let mut wma = WeightedMovingAverage::new(5);
            let mut ema = ExponentialMovingAverage::new(0.5);
            let mut ier = InverseErrorReinforcement::new(5);
            for &(t, v) in &data {
                feed(&mut wma, t, v);
                feed(&mut ema, t, v);
                feed(&mut ier, t, v);
            }
            (wma.predict(), ema.predict(), ier.predict())
        };

        let r1 = run();
        let r2 = run();
        assert_eq!(r1, r2, "results should be deterministic");
    }

    #[test]
    fn generic_function_works() {
        fn predict_with<P: JepaPredictor>(p: &mut P, readings: &[(u64, f64)]) -> f64 {
            for &(t, v) in readings {
                p.read(t, v);
                p.learn(v);
            }
            p.predict()
        }

        let data = vec![(1u64, 10.0f64), (2, 20.0), (3, 30.0)];
        let wma_pred = predict_with(&mut WeightedMovingAverage::new(5), &data);
        let ema_pred = predict_with(&mut ExponentialMovingAverage::new(0.5), &data);
        let ier_pred = predict_with(&mut InverseErrorReinforcement::new(5), &data);

        assert!(wma_pred > 0.0);
        assert!(ema_pred > 0.0);
        assert!(ier_pred > 0.0);
    }

    #[test]
    fn swap_strategies_at_runtime() {
        // Clone isn't object-safe, so we use an enum wrapper for runtime swapping
        #[derive(Clone)]
        enum AnyJepa {
            Wma(WeightedMovingAverage),
            Ema(ExponentialMovingAverage),
            Ier(InverseErrorReinforcement),
        }

        impl JepaPredictor for AnyJepa {
            fn read(&mut self, tick: u64, value: f64) {
                match self {
                    AnyJepa::Wma(p) => p.read(tick, value),
                    AnyJepa::Ema(p) => p.read(tick, value),
                    AnyJepa::Ier(p) => p.read(tick, value),
                }
            }
            fn predict(&self) -> f64 {
                match self {
                    AnyJepa::Wma(p) => p.predict(),
                    AnyJepa::Ema(p) => p.predict(),
                    AnyJepa::Ier(p) => p.predict(),
                }
            }
            fn learn(&mut self, actual: f64) {
                match self {
                    AnyJepa::Wma(p) => p.learn(actual),
                    AnyJepa::Ema(p) => p.learn(actual),
                    AnyJepa::Ier(p) => p.learn(actual),
                }
            }
            fn len(&self) -> usize {
                match self {
                    AnyJepa::Wma(p) => p.len(),
                    AnyJepa::Ema(p) => p.len(),
                    AnyJepa::Ier(p) => p.len(),
                }
            }
            fn reset(&mut self) {
                match self {
                    AnyJepa::Wma(p) => p.reset(),
                    AnyJepa::Ema(p) => p.reset(),
                    AnyJepa::Ier(p) => p.reset(),
                }
            }
        }

        let mut p = AnyJepa::Wma(WeightedMovingAverage::new(5));
        p.read(1, 10.0);
        assert_eq!(p.len(), 1);

        // Swap to EMA
        p = AnyJepa::Ema(ExponentialMovingAverage::new(0.5));
        p.read(1, 20.0);
        assert_eq!(p.len(), 1);
        let pred = p.predict();
        assert!(pred > 0.0);
    }

    #[test]
    fn surprise_bounded_across_strategies() {
        let data: Vec<(u64, f64)> = (0..20).map(|i| (i, 50.0 + (i as f64 * 0.5).sin() * 10.0)).collect();

        let mut wma = WeightedMovingAverage::new(5);
        let mut ema = ExponentialMovingAverage::new(0.5);
        let mut ier = InverseErrorReinforcement::new(5);

        let mut total_surprise = 0.0;
        for &(t, v) in &data {
            wma.read(t, v);
            ema.read(t, v);
            ier.read(t, v);

            total_surprise += wma.surprise(v) + ema.surprise(v) + ier.surprise(v);

            wma.learn(v);
            ema.learn(v);
            ier.learn(v);
        }
        // Total surprise should be finite and bounded
        assert!(total_surprise.is_finite());
        assert!(total_surprise > 0.0, "some surprise expected for oscillating input");
        assert!(total_surprise < 10000.0, "surprise should be bounded");
    }

    #[test]
    fn surprise_decreases_for_constant_input() {
        let mut ema = ExponentialMovingAverage::new(0.5);
        let mut surprises = vec![];
        for i in 0..30 {
            ema.read(i, 42.0);
            surprises.push(ema.surprise(42.0));
            ema.learn(42.0);
        }
        // Later surprises should be smaller than earlier ones
        let late_avg: f64 = surprises[20..].iter().sum::<f64>() / surprises[20..].len() as f64;
        let early_avg: f64 = surprises[..10].iter().sum::<f64>() / surprises[..10].len() as f64;
        assert!(late_avg <= early_avg, "surprise should decrease: early={early_avg}, late={late_avg}");
    }

    #[test]
    fn surprise_spikes_for_sudden_change() {
        let mut ema = ExponentialMovingAverage::new(0.5);
        // Steady state
        for i in 0..20 {
            feed(&mut ema, i, 10.0);
        }
        let steady_surprise = ema.surprise(10.0);
        // Sudden change
        ema.read(20, 10.0);
        let spike_surprise = ema.surprise(100.0);
        assert!(spike_surprise > steady_surprise, "spike={spike_surprise} should exceed steady={steady_surprise}");
    }

    #[test]
    fn reset_clears_state() {
        let mut wma = WeightedMovingAverage::new(5);
        let mut ema = ExponentialMovingAverage::new(0.5);
        let mut ier = InverseErrorReinforcement::new(5);

        for i in 0..10 {
            feed(&mut wma, i, i as f64);
            feed(&mut ema, i, i as f64);
            feed(&mut ier, i, i as f64);
        }

        wma.reset();
        ema.reset();
        ier.reset();

        assert!(wma.is_empty());
        assert!(ema.is_empty());
        assert!(ier.is_empty());
    }

    #[test]
    fn clone_works_correctly() {
        let mut wma = WeightedMovingAverage::new(5);
        wma.read(1, 10.0);
        wma.read(2, 20.0);

        let cloned = wma.clone();
        assert_eq!(cloned.len(), wma.len());
        assert_eq!(cloned.predict(), wma.predict());

        let mut ema = ExponentialMovingAverage::new(0.5);
        ema.read(1, 10.0);
        let ema_clone = ema.clone();
        assert_eq!(ema_clone.predict(), ema.predict());
    }
}
