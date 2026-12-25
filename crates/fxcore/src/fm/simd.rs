//! Small SIMD layer for the foundation-model kernels: SIMD128 intrinsics in
//! WebAssembly, plain arrays (which LLVM vectorises for the host CPU)
//! elsewhere. Only what `ops` needs: arithmetic, exp, erf-based GELU, SiLU.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::*;
    pub const L: usize = 4;
    #[derive(Clone, Copy)]
    pub struct V(v128);
    #[allow(clippy::missing_safety_doc)]
    impl V {
        #[inline(always)]
        pub fn splat(x: f32) -> V {
            V(f32x4_splat(x))
        }
        #[inline(always)]
        pub unsafe fn load(p: *const f32) -> V {
            V(v128_load(p as *const v128))
        }
        #[inline(always)]
        pub unsafe fn store(self, p: *mut f32) {
            v128_store(p as *mut v128, self.0)
        }
        #[inline(always)]
        pub fn add(self, o: V) -> V {
            V(f32x4_add(self.0, o.0))
        }
        #[inline(always)]
        pub fn sub(self, o: V) -> V {
            V(f32x4_sub(self.0, o.0))
        }
        #[inline(always)]
        pub fn mul(self, o: V) -> V {
            V(f32x4_mul(self.0, o.0))
        }
        #[inline(always)]
        pub fn div(self, o: V) -> V {
            V(f32x4_div(self.0, o.0))
        }
        /// self + a * b
        #[inline(always)]
        pub fn fma(self, a: V, b: V) -> V {
            V(f32x4_add(self.0, f32x4_mul(a.0, b.0)))
        }
        #[inline(always)]
        pub fn max(self, o: V) -> V {
            V(f32x4_pmax(self.0, o.0))
        }
        #[inline(always)]
        pub fn min(self, o: V) -> V {
            V(f32x4_pmin(self.0, o.0))
        }
        #[inline(always)]
        pub fn abs(self) -> V {
            V(f32x4_abs(self.0))
        }
        #[inline(always)]
        pub fn floor(self) -> V {
            V(f32x4_floor(self.0))
        }
        /// 2^n for whole n in the normal range
        #[inline(always)]
        pub fn pow2(self) -> V {
            V(i32x4_shl(i32x4_add(i32x4_trunc_sat_f32x4(self.0), i32x4_splat(127)), 23))
        }
        /// where self < o take a, else b
        #[inline(always)]
        pub fn lt_select(self, o: V, a: V, b: V) -> V {
            V(v128_bitselect(a.0, b.0, f32x4_lt(self.0, o.0)))
        }
        #[inline(always)]
        pub fn sum(self) -> f32 {
            let s = f32x4_add(self.0, i32x4_shuffle::<2, 3, 0, 1>(self.0, self.0));
            f32x4_extract_lane::<0>(s) + f32x4_extract_lane::<1>(s)
        }
        #[inline(always)]
        pub fn hmax(self) -> f32 {
            let s = f32x4_pmax(self.0, i32x4_shuffle::<2, 3, 0, 1>(self.0, self.0));
            f32x4_extract_lane::<0>(s).max(f32x4_extract_lane::<1>(s))
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
mod imp {
    pub const L: usize = 8;
    #[derive(Clone, Copy)]
    #[repr(align(32))]
    pub struct V([f32; L]);
    #[inline(always)]
    fn map(a: V, f: impl Fn(f32) -> f32) -> V {
        let mut r = a;
        for i in 0..L {
            r.0[i] = f(a.0[i]);
        }
        r
    }
    #[inline(always)]
    fn zip(a: V, b: V, f: impl Fn(f32, f32) -> f32) -> V {
        let mut r = a;
        for i in 0..L {
            r.0[i] = f(a.0[i], b.0[i]);
        }
        r
    }
    #[allow(clippy::missing_safety_doc)]
    impl V {
        #[inline(always)]
        pub fn splat(x: f32) -> V {
            V([x; L])
        }
        #[inline(always)]
        pub unsafe fn load(p: *const f32) -> V {
            V((p as *const [f32; L]).read_unaligned())
        }
        #[inline(always)]
        pub unsafe fn store(self, p: *mut f32) {
            (p as *mut [f32; L]).write_unaligned(self.0)
        }
        #[inline(always)]
        pub fn add(self, o: V) -> V {
            zip(self, o, |a, b| a + b)
        }
        #[inline(always)]
        pub fn sub(self, o: V) -> V {
            zip(self, o, |a, b| a - b)
        }
        #[inline(always)]
        pub fn mul(self, o: V) -> V {
            zip(self, o, |a, b| a * b)
        }
        #[inline(always)]
        pub fn div(self, o: V) -> V {
            zip(self, o, |a, b| a / b)
        }
        /// self + a * b
        #[inline(always)]
        pub fn fma(self, a: V, b: V) -> V {
            let mut r = self;
            for i in 0..L {
                r.0[i] = if cfg!(target_feature = "fma") { a.0[i].mul_add(b.0[i], self.0[i]) } else { self.0[i] + a.0[i] * b.0[i] };
            }
            r
        }
        #[inline(always)]
        pub fn max(self, o: V) -> V {
            zip(self, o, |a, b| if a > b { a } else { b })
        }
        #[inline(always)]
        pub fn min(self, o: V) -> V {
            zip(self, o, |a, b| if a < b { a } else { b })
        }
        #[inline(always)]
        pub fn abs(self) -> V {
            map(self, f32::abs)
        }
        #[inline(always)]
        pub fn floor(self) -> V {
            map(self, f32::floor)
        }
        /// 2^n for whole n in the normal range
        #[inline(always)]
        pub fn pow2(self) -> V {
            map(self, |x| f32::from_bits((((x as i32) + 127) << 23) as u32))
        }
        /// where self < o take a, else b
        #[inline(always)]
        pub fn lt_select(self, o: V, a: V, b: V) -> V {
            let mut r = a;
            for i in 0..L {
                r.0[i] = if self.0[i] < o.0[i] { a.0[i] } else { b.0[i] };
            }
            r
        }
        #[inline(always)]
        pub fn sum(self) -> f32 {
            self.0.iter().sum()
        }
        #[inline(always)]
        pub fn hmax(self) -> f32 {
            self.0.iter().cloned().fold(f32::NEG_INFINITY, f32::max)
        }
    }
}

pub use imp::{L, V};

#[inline(always)]
fn poly(x: V, c: &[f32]) -> V {
    let mut p = V::splat(c[0]);
    for &k in &c[1..] {
        p = V::splat(k).fma(p, x);
    }
    p
}

/// e^x (Cephes `expf`, about 1 ulp); arguments below -87.3 give ~1e-38.
#[inline(always)]
pub fn exp(x: V) -> V {
    let x = x.max(V::splat(-87.3)).min(V::splat(88.3));
    let n = x.mul(V::splat(std::f32::consts::LOG2_E)).add(V::splat(0.5)).floor();
    let r = x.fma(n, V::splat(-0.693_359_4)).fma(n, V::splat(2.121_944_4e-4));
    let p = poly(r, &[1.987_569_1e-4, 1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 1.666_666_5e-1, 0.5]);
    V::splat(1.0).add(r).fma(p, r.mul(r)).mul(n.pow2())
}

/// Exact GELU, x Phi(x), through the Cephes `erff` / `erfcf` expansions.
#[inline(always)]
pub fn gelu(x: V) -> V {
    let one = V::splat(1.0);
    let z = x.mul(V::splat(std::f32::consts::FRAC_1_SQRT_2));
    let a = z.abs();
    // |z| < 1: 1 + erf(z)
    let s = z.mul(z);
    let small = one.fma(z, poly(s, &[7.853_861e-5, -8.010_194e-4, 5.188_327_6e-3, -2.685_381_2e-2, 1.128_358_5e-1, -3.761_262_6e-1, std::f32::consts::FRAC_2_SQRT_PI]));
    // else through erfc(|z|)
    let am = a.max(one);
    let q = one.div(am);
    let y = q.mul(q);
    let lo = poly(y, &[2.326_82e-2, -1.387_039_4e-1, 3.687_424_7e-1, -5.824_733e-1, 6.210_004_6e-1, -4.944_515_3e-1, 3.404_88e-1, -2.741_127e-1, 5.638_259_4e-1]);
    let hi = poly(y, &[-1.047_766_4e1, 1.297_72e1, -7.495_518_7, 2.921_019, -1.015_265_3, 4.218_463_4e-1, -2.820_767_4e-1, 5.641_895e-1]);
    let c = exp(V::splat(0.0).sub(am.mul(am))).mul(q).mul(am.lt_select(V::splat(2.0), lo, hi));
    let tail = z.lt_select(V::splat(0.0), c, V::splat(2.0).sub(c));
    V::splat(0.5).mul(x).mul(a.lt_select(one, small, tail))
}

/// x / (1 + e^-x)
#[inline(always)]
pub fn silu(x: V) -> V {
    x.div(V::splat(1.0).add(exp(V::splat(0.0).sub(x))))
}

/// Apply `f` to a whole slice, a vector at a time.
#[inline(always)]
pub fn map_slice(x: &mut [f32], f: impl Fn(V) -> V) {
    let n = x.len() / L * L;
    let mut i = 0;
    while i < n {
        // SAFETY: i + L <= n <= x.len()
        unsafe {
            let p = x.as_mut_ptr().add(i);
            f(V::load(p)).store(p);
        }
        i += L;
    }
    if n < x.len() {
        let mut t = [0f32; L];
        t[..x.len() - n].copy_from_slice(&x[n..]);
        // SAFETY: t holds L values
        unsafe { f(V::load(t.as_ptr())).store(t.as_mut_ptr()) };
        let r = x.len() - n;
        x[n..].copy_from_slice(&t[..r]);
    }
}
