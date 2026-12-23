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
