/// Fast wyrand generator.
#[derive(Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(a: u64, b: u64) -> Self {
        let mut r = Rng(a.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ b.wrapping_mul(0xD1B5_4A32_D192_ED03));
        r.next_u64();
        r.next_u64();
        r
    }
    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0xA076_1D64_78BD_642F);
        let t = (self.0 as u128).wrapping_mul((self.0 ^ 0xE703_7ED1_A0B4_28DB) as u128);
        ((t >> 64) ^ t) as u64
    }
    /// Uniform in [0, 1).
    #[inline(always)]
    pub fn f(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }
    #[inline(always)]
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
    /// Exponentially distributed optical depth.
    #[inline(always)]
    pub fn exp(&mut self) -> f32 {
        -(1.0 - self.f()).ln()
    }
    pub fn gauss(&mut self) -> f32 {
        let r = (2.0 * self.exp()).sqrt();
        r * (std::f32::consts::TAU * self.f()).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distributions_have_the_right_moments() {
        let mut r = Rng::new(1, 2);
        let n = 400_000;
        let mean = |f: &mut dyn FnMut() -> f32| (0..n).map(|_| f() as f64).sum::<f64>() / n as f64;
        assert!((mean(&mut || r.f()) - 0.5).abs() < 0.003);
        assert!((mean(&mut || r.exp()) - 1.0).abs() < 0.01);
        assert!((mean(&mut || r.range(-3.0, 5.0)) - 1.0).abs() < 0.03);
        assert!(mean(&mut || r.gauss()).abs() < 0.01);
        assert!((mean(&mut || r.gauss().powi(2)) - 1.0).abs() < 0.02);
    }

    #[test]
    fn uniform_and_never_one() {
        let mut r = Rng::new(7, 7);
        let mut bins = [0u32; 32];
        for _ in 0..320_000 {
            let v = r.f();
            assert!((0.0..1.0).contains(&v));
            bins[(v * 32.0) as usize] += 1;
        }
        let chi: f64 = bins.iter().map(|b| (*b as f64 - 10_000.0).powi(2) / 10_000.0).sum();
        assert!(chi < 80.0, "chi2 {chi} with 31 degrees of freedom");
    }

    /// Neighboring pixels and passes must not get related sequences.
    #[test]
    fn neighboring_seeds_are_independent() {
        for (da, db) in [(1, 0), (0, 1), (1, 1)] {
            let (mut xy, n) = (0.0f64, 100_000u64);
            for i in 0..n {
                let (mut a, mut b) = (Rng::new(i, 5), Rng::new(i + da, 5 + db));
                xy += (a.f() as f64 - 0.5) * (b.f() as f64 - 0.5) * 12.0;
            }
            assert!((xy / n as f64).abs() < 0.02, "correlation {}", xy / n as f64);
        }
        let run = |a, b| (0..8).scan(Rng::new(a, b), |r, _| Some(r.next_u64())).collect::<Vec<_>>();
        assert_eq!(run(3, 4), run(3, 4));
        assert_ne!(run(3, 4), run(4, 3));
    }
}
